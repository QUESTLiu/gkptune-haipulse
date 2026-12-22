"""1D Fourier Neural Operator for gate-param → pulse mapping.

Standard FNO architecture (Li et al. 2021): lift point-wise input features to a
hidden width, apply N FNO blocks (each: spectral conv on the time dimension +
pointwise 1×1 conv, GELU), project to the 2-channel pulse output.

Input layout. The FNO consumes the same per-timestep features the MLP sees
([qctrl/envs/qcm_env.py:_build_obs](src/qctrl/envs/qcm_env.py)): a 1D sequence
of length T=200, channels = 1 (t_norm) + 2·K_t (time-Fourier) + 1
(gate-param normalized) + 2·K_th (gate-param Fourier) + 3 (delta/eta/phi0
normalized). Most channels are constant across T; only the time-Fourier
channels vary. The spectral conv processes the time dimension and produces
per-timestep outputs.

This module is standalone.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    """1D spectral conv: rFFT → mode-wise complex multiply (lowest `modes`
    frequencies) → irFFT.

    Parameter count: 2·in·out·modes real numbers (real + imag).
    """

    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 1.0 / (in_channels * out_channels)
        self.weight_re = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))
        self.weight_im = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, T)
        B, _, T = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)  # (B, C_in, T//2+1) complex
        out_ft = torch.zeros(B, self.out_channels, T // 2 + 1, dtype=x_ft.dtype, device=x.device)
        m = min(self.modes, x_ft.shape[-1])
        weight = torch.complex(self.weight_re[:, :, :m], self.weight_im[:, :, :m])
        out_ft[:, :, :m] = torch.einsum("bct,cot->bot", x_ft[:, :, :m], weight)
        return torch.fft.irfft(out_ft, n=T, dim=-1)


class FNOBlock(nn.Module):
    """Spectral conv + pointwise 1×1 conv with GELU residual."""

    def __init__(self, width: int, modes: int):
        super().__init__()
        self.spectral = SpectralConv1d(width, width, modes)
        self.pointwise = nn.Conv1d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.spectral(x) + self.pointwise(x))


class FNO1d(nn.Module):
    """1D FNO: (B, T, c_in) → (B, T, c_out).

    Defaults: width=64, modes=16, n_layers=4. Parameter count ≈
    c_in*width + n_layers*(2*width^2*modes + width^2 + width) + width*c_out
    plus projection MLP (width → 2·width → c_out).
    """

    def __init__(
        self,
        c_in: int,
        c_out: int = 2,
        width: int = 64,
        modes: int = 16,
        n_layers: int = 4,
    ):
        super().__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.width = width
        self.modes = modes
        self.n_layers = n_layers
        self.lift = nn.Conv1d(c_in, width, kernel_size=1)
        self.blocks = nn.ModuleList([FNOBlock(width, modes) for _ in range(n_layers)])
        self.project = nn.Sequential(
            nn.Conv1d(width, 2 * width, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(2 * width, c_out, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, c_in) → output (B, T, c_out)
        x = x.transpose(1, 2)  # (B, c_in, T)
        x = self.lift(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.project(x)
        return x.transpose(1, 2)  # (B, T, c_out)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
