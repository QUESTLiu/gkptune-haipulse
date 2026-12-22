"""JAX 1D Fourier Neural Operator (mirrors models/fno.py, but pure JAX).

Why a JAX port: for end-to-end training against the differentiable Lindblad
propagator (engine/lindblad_propagator.py — also JAX), we need a single-
framework gradient path. Mixing PyTorch FNO + JAX Lindblad would require
custom_vjp glue or framework bridging; a hand-rolled JAX FNO is simpler.

Architecture matches `models/fno.py`:
  - lift (1×1 conv): c_in → width
  - n_layers FNO blocks, each: SpectralConv1d(width, width, modes) + 1×1 conv,
    GELU on the sum
  - project: 1×1 conv width → 2·width, GELU, 1×1 conv 2·width → c_out

Defaults width=64, modes=16, n_layers=4. Same ~554k params as the PyTorch
version. Parameters stored as a flat dict / pytree (no flax/equinox dependency).

Pure functions:
  init_params(rng, c_in, c_out, width, modes, n_layers) → params (PyTree)
  forward(params, x)                                    → y of shape (B, T, c_out)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

# ---------- init helpers ----------


def _init_complex(rng, shape, scale):
    re_key, im_key = jax.random.split(rng)
    re = scale * jax.random.normal(re_key, shape)
    im = scale * jax.random.normal(im_key, shape)
    return re, im


def _init_conv1d(rng, in_c: int, out_c: int):
    # 1×1 conv weights = small Linear. He-uniform style.
    fan_in = in_c
    bound = (3.0 / max(fan_in, 1)) ** 0.5
    w = jax.random.uniform(rng, (out_c, in_c), minval=-bound, maxval=bound)
    b = jnp.zeros((out_c,))
    return {"w": w, "b": b}


def _init_spectral_conv(rng, in_c: int, out_c: int, modes: int):
    scale = 1.0 / (in_c * out_c)
    re, im = _init_complex(rng, (in_c, out_c, modes), scale)
    return {"re": re, "im": im}


def init_params(
    rng,
    c_in: int,
    c_out: int = 2,
    width: int = 64,
    modes: int = 16,
    n_layers: int = 4,
) -> tuple[dict, dict]:
    """Return (params, config). `params` is a pure-array pytree suitable for
    jax.grad; `config` is the static metadata (ints) needed to reconstruct
    the architecture. Pass `config["modes"]` (or just the config dict) to
    forward().
    """
    k0, k1, k2, k3 = jax.random.split(rng, 4)
    p = {
        "lift": _init_conv1d(k0, c_in, width),
        "blocks": [],
        "proj1": _init_conv1d(k1, width, 2 * width),
        "proj2": _init_conv1d(k2, 2 * width, c_out),
    }
    sub_keys = jax.random.split(k3, n_layers)
    for li in range(n_layers):
        ks, kp = jax.random.split(sub_keys[li])
        p["blocks"].append(
            {
                "spec": _init_spectral_conv(ks, width, width, modes),
                "point": _init_conv1d(kp, width, width),
            }
        )
    config = {
        "c_in": int(c_in),
        "c_out": int(c_out),
        "width": int(width),
        "modes": int(modes),
        "n_layers": int(n_layers),
    }
    return p, config


# ---------- forward primitives ----------


def _conv1d_pointwise(w: jnp.ndarray, b: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """1×1 conv along channel axis. x: (B, C_in, T) → (B, C_out, T)."""
    return jnp.einsum("oc,bct->bot", w, x) + b[None, :, None]


def _spectral_conv_1d(re: jnp.ndarray, im: jnp.ndarray, x: jnp.ndarray, modes: int) -> jnp.ndarray:
    """Spectral conv: rFFT, mode-wise complex multiply (first `modes`), irFFT.

    x: (B, C_in, T) real. Returns (B, C_out, T) real.
    re/im: (C_in, C_out, modes) real arrays for the complex weight.
    """
    B, _, T = x.shape
    x_ft = jnp.fft.rfft(x, axis=-1)  # (B, C_in, T//2+1) complex
    m = min(modes, x_ft.shape[-1])
    weight = re[:, :, :m] + 1j * im[:, :, :m]  # (C_in, C_out, m) complex
    out_ft_low = jnp.einsum("cot,bct->bot", weight, x_ft[:, :, :m])
    # Zero-pad the remaining modes.
    C_out = re.shape[1]
    pad_zeros = jnp.zeros((B, C_out, x_ft.shape[-1] - m), dtype=out_ft_low.dtype)
    out_ft = jnp.concatenate([out_ft_low, pad_zeros], axis=-1)
    return jnp.fft.irfft(out_ft, n=T, axis=-1).real


def _fno_block(block_params: dict, x: jnp.ndarray, modes: int) -> jnp.ndarray:
    s = _spectral_conv_1d(block_params["spec"]["re"], block_params["spec"]["im"], x, modes)
    p = _conv1d_pointwise(block_params["point"]["w"], block_params["point"]["b"], x)
    # Use exact (erf-based) GELU to match PyTorch's F.gelu default. JAX's
    # default is the tanh approximation, which diverges from PyTorch by ~1e-4
    # per layer and ~1e-3 overall — enough to break PyTorch→JAX FNO weight
    # transfer (see scripts/diagnostics/torch_fno_to_jax.py).
    return jax.nn.gelu(s + p, approximate=False)


def forward(params: dict, x: jnp.ndarray, modes: int) -> jnp.ndarray:
    """Run FNO. x: (B, T, c_in) → (B, T, c_out). `modes` is the spectral-conv
    truncation (static; pass `config["modes"]`)."""
    # to channel-first
    h = jnp.transpose(x, (0, 2, 1))  # (B, c_in, T)
    h = _conv1d_pointwise(params["lift"]["w"], params["lift"]["b"], h)
    for blk in params["blocks"]:
        h = _fno_block(blk, h, modes)
    h = _conv1d_pointwise(params["proj1"]["w"], params["proj1"]["b"], h)
    h = jax.nn.gelu(h, approximate=False)
    h = _conv1d_pointwise(params["proj2"]["w"], params["proj2"]["b"], h)
    return jnp.transpose(h, (0, 2, 1))  # (B, T, c_out)


def n_params(params: dict) -> int:
    total = 0
    for leaf in jax.tree_util.tree_leaves(params):
        if isinstance(leaf, jnp.ndarray):
            total += leaf.size
    return int(total)


# ---------------------------------------------------------------------------
# γ-conditioned variant (2026-07-27, phase-2 pilot).
#
# Adds one input channel that carries a normalized dephasing rate γ_norm so
# that a single trained model can be evaluated at any γ in the training
# range. Layer counts, widths, mode cutoff, and forward logic are IDENTICAL
# to the plain FNO above; the ONLY change is that the lift-conv's input
# dimension is c_in_base + 1 (one extra channel for γ_norm).
#
# Nothing above this line is touched: the plain FNO's init_params/forward
# entry points continue to work exactly as before. Existing checkpoints
# produced from init_params(...) are unaffected. Loaders that pad the lift
# weight from c_in_base → c_in_base + 1 (adding a zero column for the γ
# channel) can warm-start a γ-conditioned model from a plain-FNO ckpt.
# ---------------------------------------------------------------------------


def _gamma_norm(gamma_hz: float | jnp.ndarray) -> jnp.ndarray:
    """Normalize a dephasing rate in Hz to the [-1, 1] range expected by
    FNOGammaConditioned.forward.

    Encoding convention (see FNOGammaConditioned docstring): γ_norm =
    (γ_hz - 20) / 20 maps γ_hz ∈ [0, 40] to γ_norm ∈ [-1, 1]. Values outside
    this range are NOT clipped — the caller is responsible for staying in
    the training envelope if they want in-distribution behavior.
    """
    return (jnp.asarray(gamma_hz) - 20.0) / 20.0


class FNOGammaConditioned:
    """γ-conditioned Fourier Neural Operator.

    Shape convention:
      input  x           : (B, T, c_in_base)                  — obs sequence
      input  gamma_norm  : scalar OR (B,) OR (B, 1)           — normalized γ
      internal input     : (B, T, c_in_base + 1)              — after concat
      output y           : (B, T, c_out)                      — pulse

    Condition vector: γ_norm ∈ [-1, 1] is broadcast to (B, T, 1) and
    concatenated as the LAST channel of x, so lift-conv receives a
    (c_in_base + 1)-wide input. Encoding convention:
        γ_norm = (γ_hz - 20) / 20      normalizes [0, 40] → [-1, 1]

    Everything else — spectral-conv structure, per-block point conv, GELU
    activation, projection head — is identical to the plain FNO. Weight
    dtypes / init distributions match. The class is a thin static-method
    wrapper around the module-level init_params / forward so the two paths
    share every internal primitive.
    """

    @staticmethod
    def init_params(
        rng,
        c_in_base: int = 69,
        c_out: int = 2,
        width: int = 64,
        modes: int = 16,
        n_layers: int = 4,
        gamma_range: tuple[float, float] = (0.0, 40.0),
    ) -> tuple[dict, dict]:
        """Initialize params for the γ-conditioned FNO.

        `c_in_base` is the OBSERVATION channel count (69 for our env). The
        underlying FNO is built with c_in = c_in_base + 1 so lift-conv
        absorbs the γ_norm channel.

        Config metadata carries `gamma_conditioned: True`, the base c_in,
        and the γ range this model was TRAINED on (recorded for
        provenance and picked up by downstream eval scripts).
        """
        params, config = init_params(
            rng,
            c_in=c_in_base + 1,
            c_out=c_out,
            width=width,
            modes=modes,
            n_layers=n_layers,
        )
        config = {
            **config,
            "gamma_conditioned": True,
            "c_in_base": int(c_in_base),
            "gamma_range": [float(gamma_range[0]), float(gamma_range[1])],
        }
        return params, config

    @staticmethod
    def forward(
        params: dict,
        x: jnp.ndarray,
        gamma_norm: float | jnp.ndarray,
        modes: int,
    ) -> jnp.ndarray:
        """Forward the FNO with γ-conditioning.

        Args:
          params:      pytree from `FNOGammaConditioned.init_params(...)`
          x:           (B, T, c_in_base) real observation sequence
          gamma_norm:  scalar or (B,) — γ_norm = (γ_hz - 20) / 20
          modes:       spectral-conv cutoff (from config["modes"])
        """
        B, T, _ = x.shape
        gn = jnp.asarray(gamma_norm)
        if gn.ndim == 0:
            gn = jnp.broadcast_to(gn, (B,))
        # (B,) → (B, 1, 1) → (B, T, 1) — one γ per sample, tiled over time.
        gn_channel = jnp.broadcast_to(gn.reshape(B, 1, 1), (B, T, 1)).astype(x.dtype)
        x_gc = jnp.concatenate([x, gn_channel], axis=-1)  # (B, T, c_in_base + 1)
        return forward(params, x_gc, modes)


# ---------------------------------------------------------------------------
# FiLM-conditioned variant (Phase-5 v1 Option C, 2026-08-11).
#
# Design: V1_POSTMORTEM.md §19.
#
# Adds a small FiLM MLP that reads a conditioning vector (γ_norm, T_norm)
# and produces (scale, shift) affine parameters per block, applied to the
# hidden state after `spec + point` and before GELU (standard FiLM per
# Perez et al. 2017).
#
# Nothing above this line is touched: plain `forward()` and
# `FNOGammaConditioned.forward()` continue to work unchanged.
#
# Params layout when FiLM is enabled:
#   {
#     "lift": {...},      # unchanged from init_params
#     "blocks": [...],    # unchanged
#     "proj1": {...},     # unchanged
#     "proj2": {...},     # unchanged
#     "film_mlp": {
#       "hidden": {"w": (H, cond_dim), "b": (H,)},
#       "out":    {"w": (2*width*n_layers, H), "b": (2*width*n_layers,)},
#     },
#   }
#
# Identity-at-init: when film_init_scale=0.0 (default), the FiLM MLP's
# "out" layer has weights = 0 and biases arranged so scale=1, shift=0 at
# every block → FiLM path is exactly identity at step 0 regardless of the
# input conditioning vector.  Warm-starting from a non-FiLM ckpt (v0r) with
# identity-init FiLM reproduces v0r's forward pass byte-for-byte at (γ=18,
# T=100), preserving the val_anchor at step 0.
# ---------------------------------------------------------------------------


def _init_film_mlp(
    rng, cond_dim: int, width: int, n_layers: int, hidden_dim: int, final_scale: float = 0.0
) -> dict:
    """Initialize the FiLM MLP.

    Layout:
      hidden : Linear(cond_dim → hidden_dim), He-uniform bias 0.
      out    : Linear(hidden_dim → 2 · width · n_layers), weights scaled
               by `final_scale`; biases set to [1]*width + [0]*width
               repeated n_layers times (per-block [scale, shift] init).

    final_scale = 0.0 → FiLM MLP is identity for ANY input (strict identity).
    final_scale > 0.0 → FiLM contributes a small perturbation at step 0
                       (analogous to --warm-start-new-channel-init-scale).
    """
    k_hidden, k_out = jax.random.split(rng)
    # Hidden layer — He-uniform init.
    bound_h = (3.0 / max(cond_dim, 1)) ** 0.5
    hidden_w = jax.random.uniform(k_hidden, (hidden_dim, cond_dim), minval=-bound_h, maxval=bound_h)
    hidden_b = jnp.zeros((hidden_dim,))

    # Output layer — weights scaled by final_scale (strict identity at 0.0).
    out_dim = 2 * width * n_layers
    if float(final_scale) == 0.0:
        out_w = jnp.zeros((out_dim, hidden_dim))
    else:
        bound_o = (3.0 / max(hidden_dim, 1)) ** 0.5 * float(final_scale)
        out_w = jax.random.uniform(k_out, (out_dim, hidden_dim), minval=-bound_o, maxval=bound_o)
    # Bias layout per block: [scale_k (width, init 1), shift_k (width, init 0)]
    scale_ones = jnp.ones((width,))
    shift_zeros = jnp.zeros((width,))
    out_b = jnp.tile(jnp.concatenate([scale_ones, shift_zeros]), n_layers)
    return {
        "hidden": {"w": hidden_w, "b": hidden_b},
        "out": {"w": out_w, "b": out_b},
    }


def _film_mlp_forward(film_params: dict, cond: jnp.ndarray) -> jnp.ndarray:
    """cond: (B, cond_dim) → (B, 2·width·n_layers) real."""
    h = jnp.einsum("oc,bc->bo", film_params["hidden"]["w"], cond) + film_params["hidden"]["b"]
    # Exact (erf) GELU to match the rest of the model.
    h = jax.nn.gelu(h, approximate=False)
    return jnp.einsum("oc,bc->bo", film_params["out"]["w"], h) + film_params["out"]["b"]


def _film_block(
    block_params: dict, x: jnp.ndarray, modes: int, film_scale: jnp.ndarray, film_shift: jnp.ndarray
) -> jnp.ndarray:
    """FNO block with a per-block FiLM affine applied to (spec + point)
    BEFORE GELU (standard FiLM placement).

    x:           (B, C, T) — hidden state entering the block.
    film_scale:  (B, C)    — per-sample per-channel scale factor.
    film_shift:  (B, C)    — per-sample per-channel additive shift.
    Returns:     (B, C, T).
    """
    s = _spectral_conv_1d(block_params["spec"]["re"], block_params["spec"]["im"], x, modes)
    p = _conv1d_pointwise(block_params["point"]["w"], block_params["point"]["b"], x)
    y = s + p
    # Broadcast (B, C) → (B, C, 1) → (B, C, T).
    y = film_scale[..., None] * y + film_shift[..., None]
    return jax.nn.gelu(y, approximate=False)


def film_forward(params: dict, x: jnp.ndarray, cond: jnp.ndarray, modes: int) -> jnp.ndarray:
    """FiLM-conditioned FNO forward.

    Args:
      params:  pytree with the standard FNO subtrees plus 'film_mlp'.
      x:       (B, T, c_in) — observation sequence (γ_norm still in obs).
      cond:    (B, cond_dim) — FiLM conditioning inputs (raw scalars or
               a multi-scalar Fourier encoding thereof).
      modes:   int — spectral-conv cutoff.

    Returns: (B, T, c_out).
    """
    B, _T, _ = x.shape
    n_layers = len(params["blocks"])
    # lift.w shape is (width, c_in) — first axis is the output width.
    width = params["lift"]["w"].shape[0]

    # FiLM MLP produces per-block scale + shift.
    film_out = _film_mlp_forward(params["film_mlp"], cond)  # (B, 2·width·n_layers)
    film_out = film_out.reshape(B, n_layers, 2, width)

    h = jnp.transpose(x, (0, 2, 1))  # (B, c_in, T)
    h = _conv1d_pointwise(params["lift"]["w"], params["lift"]["b"], h)
    for k, blk in enumerate(params["blocks"]):
        scale_k = film_out[:, k, 0, :]  # (B, width)
        shift_k = film_out[:, k, 1, :]
        h = _film_block(blk, h, modes, scale_k, shift_k)
    h = _conv1d_pointwise(params["proj1"]["w"], params["proj1"]["b"], h)
    h = jax.nn.gelu(h, approximate=False)
    h = _conv1d_pointwise(params["proj2"]["w"], params["proj2"]["b"], h)
    return jnp.transpose(h, (0, 2, 1))


def init_film_params(
    rng,
    c_in: int,
    cond_dim: int,
    c_out: int = 2,
    width: int = 64,
    modes: int = 16,
    n_layers: int = 4,
    film_hidden_dim: int = 64,
    film_init_scale: float = 0.0,
) -> tuple[dict, dict]:
    """Initialize params for the FiLM-conditioned FNO.

    Trunk (lift + blocks + proj1 + proj2) uses the same init as
    `init_params`.  FiLM MLP is initialized to identity when
    `film_init_scale = 0.0` (default).

    Config metadata records `film_conditioning: True`, the FiLM hidden
    dim, the conditioning-vector dim, and the init scale used, so the
    forward can be reconstructed from a checkpoint.
    """
    k_fno, k_film = jax.random.split(rng)
    fno_params, fno_config = init_params(k_fno, c_in, c_out, width, modes, n_layers)
    film_params = _init_film_mlp(
        k_film, cond_dim, width, n_layers, film_hidden_dim, final_scale=film_init_scale
    )
    params = {**fno_params, "film_mlp": film_params}
    config = {
        **fno_config,
        "film_conditioning": True,
        "film_hidden_dim": int(film_hidden_dim),
        "film_cond_dim": int(cond_dim),
        "film_init_scale": float(film_init_scale),
    }
    return params, config


def attach_film_to_warmstart(
    source_params: dict,
    cond_dim: int,
    film_hidden_dim: int,
    film_init_scale: float,
    rng,
) -> dict:
    """Attach a fresh FiLM MLP subtree to warm-start FNO params.

    Used when warm-starting from a non-FiLM checkpoint (e.g. v0r) into a
    FiLM training run: the FNO trunk is direct-copied from the source,
    and a fresh `film_mlp` subtree is spliced in.  If `film_init_scale`
    is 0 the FiLM path is strict identity → the warm-started model
    reproduces the source's forward pass at step 0.

    If the source already has a `film_mlp` subtree, this is a no-op:
    the source params are returned unchanged (caller wanted a direct-
    copy warm-start of an already-FiLM ckpt).
    """
    if "film_mlp" in source_params:
        return source_params
    n_layers = len(source_params["blocks"])
    width = source_params["lift"]["w"].shape[0]
    film_params = _init_film_mlp(
        rng, cond_dim, width, n_layers, film_hidden_dim, final_scale=film_init_scale
    )
    return {**source_params, "film_mlp": film_params}
