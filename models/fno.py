from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# Norm helpers
NormType = Literal["none", "instance", "batch", "layer"]


def _make_norm_1d(norm: NormType, channels: int) -> nn.Module:
    if norm == "none":
        return nn.Identity()
    if norm == "instance":
        return nn.InstanceNorm1d(channels, affine=True)
    if norm == "batch":
        return nn.BatchNorm1d(channels)
    if norm == "layer":
        return nn.GroupNorm(1, channels)
    raise ValueError(f"Unknown norm='{norm}'.")


def _make_norm_2d(norm: NormType, channels: int) -> nn.Module:
    if norm == "none":
        return nn.Identity()
    if norm == "instance":
        return nn.InstanceNorm2d(channels, affine=True)
    if norm == "batch":
        return nn.BatchNorm2d(channels)
    if norm == "layer":
        return nn.GroupNorm(1, channels)
    raise ValueError(f"Unknown norm='{norm}'.")


def _make_norm_3d(norm: NormType, channels: int) -> nn.Module:
    if norm == "none":
        return nn.Identity()
    if norm == "instance":
        return nn.InstanceNorm3d(channels, affine=True)
    if norm == "batch":
        return nn.BatchNorm3d(channels)
    if norm == "layer":
        return nn.GroupNorm(1, channels)
    raise ValueError(f"Unknown norm='{norm}'.")


def _activation_fn(name: Literal["gelu", "relu", "silu"]) -> Callable[[torch.Tensor], torch.Tensor]:
    if name == "gelu":
        return F.gelu
    if name == "relu":
        return F.relu
    if name == "silu":
        return F.silu
    raise ValueError("activation must be one of: gelu, relu, silu")



# Grid helpers

def _grid_1d(B: int, N: int, device: torch.device, a=-1.0, b=1.0) -> torch.Tensor:
    x = torch.linspace(a, b, N, device=device).view(1, N, 1).repeat(B, 1, 1)  # (B, N, 1)
    return x


def _grid_2d(B: int, H: int, W: int, device: torch.device, a=-1.0, b=1.0) -> torch.Tensor:
    yy = torch.linspace(a, b, H, device=device).view(1, H, 1, 1).repeat(B, 1, W, 1)  # (B,H,W,1)
    xx = torch.linspace(a, b, W, device=device).view(1, 1, W, 1).repeat(B, H, 1, 1)  # (B,H,W,1)
    return torch.cat([xx, yy], dim=-1)  # (B,H,W,2)


def _grid_3d(B: int, D: int, H: int, W: int, device: torch.device, a=-1.0, b=1.0) -> torch.Tensor:
    zz = torch.linspace(a, b, D, device=device).view(1, D, 1, 1, 1).repeat(B, 1, H, W, 1)  # (B,D,H,W,1)
    yy = torch.linspace(a, b, H, device=device).view(1, 1, H, 1, 1).repeat(B, D, 1, W, 1)  # (B,D,H,W,1)
    xx = torch.linspace(a, b, W, device=device).view(1, 1, 1, W, 1).repeat(B, D, H, 1, 1)  # (B,D,H,W,1)
    return torch.cat([xx, yy, zz], dim=-1)  # (B,D,H,W,3)



# Spectral Convs

class SpectralConv1d(nn.Module):
    """(B,C,N) -> (B,C_out,N) via rFFT and mode multiplication."""
    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        if modes <= 0:
            raise ValueError("modes must be positive.")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes = int(modes)

        scale = 1.0 / (self.in_channels * self.out_channels)
        self.weights = nn.Parameter(scale * torch.rand(self.in_channels, self.out_channels, self.modes, 2))

    @staticmethod
    def _compl_mul(inp: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bik,iok->bok", inp, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, N = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)  # (B,C_in,K)
        out_ft = torch.zeros(B, self.out_channels, N // 2 + 1, device=x.device, dtype=torch.cfloat)

        k = min(self.modes, x_ft.shape[-1])
        w = torch.view_as_complex(self.weights)[..., :k]  # (C_in,C_out,k)
        out_ft[..., :k] = self._compl_mul(x_ft[..., :k], w)
        return torch.fft.irfft(out_ft, n=N, dim=-1)


class SpectralConv2d(nn.Module):
    """(B,C,H,W) -> (B,C_out,H,W) via rFFT2 and two-sided low-mode multiplication."""
    def __init__(self, in_channels: int, out_channels: int, modes: Tuple[int, int]):
        super().__init__()
        m1, m2 = int(modes[0]), int(modes[1])
        if m1 <= 0 or m2 <= 0:
            raise ValueError("modes must be positive.")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes1, self.modes2 = m1, m2

        scale = 1.0 / (self.in_channels * self.out_channels)
        # weights: (C_in, C_out, modes1, modes2) as complex 
        self.weights = nn.Parameter(
            scale * torch.rand(self.in_channels, self.out_channels, self.modes1, self.modes2, 2)
        )

    @staticmethod
    def _compl_mul(inp: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # inp: (B,C_in,K1,K2), w: (C_in,C_out,K1,K2) -> (B,C_out,K1,K2)
        return torch.einsum("bixy,ioxy->boxy", inp, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected x with shape (B,C,H,W), got {tuple(x.shape)}")

        B, _, H, W = x.shape
        x_ft = torch.fft.rfft2(x, dim=(-2, -1))  # (B, C_in, H, W//2+1)

        out_ft = torch.zeros(
            B, self.out_channels, H, W // 2 + 1, device=x.device, dtype=torch.cfloat
        )

        k1 = min(self.modes1, H)
        k2 = min(self.modes2, W // 2 + 1)

        w = torch.view_as_complex(self.weights)  # (C_in, C_out, modes1, modes2)

        # top-left corner (low k_y, low k_x)
        out_ft[:, :, :k1, :k2] = self._compl_mul(x_ft[:, :, :k1, :k2], w[:, :, :k1, :k2])

        # bottom-left corner (negative k_y, low k_x)
        out_ft[:, :, -k1:, :k2] = self._compl_mul(x_ft[:, :, -k1:, :k2], w[:, :, :k1, :k2])

        return torch.fft.irfft2(out_ft, s=(H, W), dim=(-2, -1))


class SpectralConv3d(nn.Module):
    """(B,C,D,H,W) -> (B,C_out,D,H,W) via rFFT3 and two-sided low-mode multiplication."""
    def __init__(self, in_channels: int, out_channels: int, modes: Tuple[int, int, int]):
        super().__init__()
        m1, m2, m3 = int(modes[0]), int(modes[1]), int(modes[2])
        if m1 <= 0 or m2 <= 0 or m3 <= 0:
            raise ValueError("modes must be positive.")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes1, self.modes2, self.modes3 = m1, m2, m3

        scale = 1.0 / (self.in_channels * self.out_channels)
        self.weights = nn.Parameter(
            scale * torch.rand(self.in_channels, self.out_channels, self.modes1, self.modes2, self.modes3, 2)
        )

    @staticmethod
    def _compl_mul(inp: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # inp: (B,C_in,K1,K2,K3), w: (C_in,C_out,K1,K2,K3) -> (B,C_out,K1,K2,K3)
        return torch.einsum("bixyz,ioxyz->boxyz", inp, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected x with shape (B,C,D,H,W), got {tuple(x.shape)}")

        B, _, D, H, W = x.shape
        x_ft = torch.fft.rfftn(x, dim=(-3, -2, -1))  # (B, C_in, D, H, W//2+1)

        out_ft = torch.zeros(
            B, self.out_channels, D, H, W // 2 + 1, device=x.device, dtype=torch.cfloat
        )

        k1 = min(self.modes1, D)
        k2 = min(self.modes2, H)
        k3 = min(self.modes3, W // 2 + 1)

        w = torch.view_as_complex(self.weights)  # (C_in,C_out,m1,m2,m3)

        # (+D, +H)
        out_ft[:, :, :k1, :k2, :k3] = self._compl_mul(
            x_ft[:, :, :k1, :k2, :k3], w[:, :, :k1, :k2, :k3]
        )
        # (-D, +H)
        out_ft[:, :, -k1:, :k2, :k3] = self._compl_mul(
            x_ft[:, :, -k1:, :k2, :k3], w[:, :, :k1, :k2, :k3]
        )
        # (+D, -H)
        out_ft[:, :, :k1, -k2:, :k3] = self._compl_mul(
            x_ft[:, :, :k1, -k2:, :k3], w[:, :, :k1, :k2, :k3]
        )
        # (-D, -H)
        out_ft[:, :, -k1:, -k2:, :k3] = self._compl_mul(
            x_ft[:, :, -k1:, -k2:, :k3], w[:, :, :k1, :k2, :k3]
        )

        return torch.fft.irfftn(out_ft, s=(D, H, W), dim=(-3, -2, -1))




# Configs

@dataclass
class FNO1dConfig:
    modes: int = 16
    width: int = 64
    n_layers: int = 4
    in_channels: int = 1
    out_channels: int = 1
    lift_dim: Optional[int] = None
    use_grid: bool = True
    norm: NormType = "instance"
    activation: Literal["gelu", "relu", "silu"] = "gelu"
    grid_min: float = -1.0
    grid_max: float = 1.0


@dataclass
class FNO2dConfig:
    modes: Tuple[int, int] = (16, 16)
    width: int = 64
    n_layers: int = 4
    in_channels: int = 1
    out_channels: int = 1
    lift_dim: Optional[int] = None
    use_grid: bool = True
    norm: NormType = "instance"
    activation: Literal["gelu", "relu", "silu"] = "gelu"
    grid_min: float = -1.0
    grid_max: float = 1.0


@dataclass
class FNO3dConfig:
    modes: Tuple[int, int, int] = (12, 12, 12)
    width: int = 48
    n_layers: int = 4
    in_channels: int = 1
    out_channels: int = 1
    lift_dim: Optional[int] = None
    use_grid: bool = True
    norm: NormType = "instance"
    activation: Literal["gelu", "relu", "silu"] = "gelu"
    grid_min: float = -1.0
    grid_max: float = 1.0





# Models

class FNO1d(nn.Module):
    """
    Input:
      - (B,N) or (B,N,Cin)
    Output:
      - (B,N) if out_channels==1 else (B,N,Cout)
    """
    def __init__(self, cfg: FNO1dConfig):
        super().__init__()
        self.cfg = cfg
        act = _activation_fn(cfg.activation)
        self._act = act

        extra = 1 if cfg.use_grid else 0
        lifted_in = cfg.in_channels + extra

        if cfg.lift_dim is None:
            self.lift = nn.Linear(lifted_in, cfg.width)
        else:
            self.lift = nn.Sequential(nn.Linear(lifted_in, cfg.lift_dim), nn.GELU(), nn.Linear(cfg.lift_dim, cfg.width))

        self.spectral = nn.ModuleList([SpectralConv1d(cfg.width, cfg.width, cfg.modes) for _ in range(cfg.n_layers)])
        self.pointwise = nn.ModuleList([nn.Conv1d(cfg.width, cfg.width, 1) for _ in range(cfg.n_layers)])
        self.norms = nn.ModuleList([_make_norm_1d(cfg.norm, cfg.width) for _ in range(cfg.n_layers)])

        self.head = nn.Sequential(nn.Linear(cfg.width, 128), nn.GELU(), nn.Linear(128, cfg.out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(-1)  # (B,N,1)
        if x.ndim != 3:
            raise ValueError(f"Expected (B,N) or (B,N,C), got {tuple(x.shape)}")

        B, N, C = x.shape
        if C != self.cfg.in_channels:
            raise ValueError(f"Expected in_channels={self.cfg.in_channels}, got {C}")

        if self.cfg.use_grid:
            g = _grid_1d(B, N, x.device, self.cfg.grid_min, self.cfg.grid_max)
            x = torch.cat([x, g], dim=-1)

        x = self.lift(x)          # (B,N,width)
        x = x.permute(0, 2, 1)    # (B,width,N)

        for k in range(self.cfg.n_layers):
            y = self.spectral[k](self.norms[k](x))
            z = self.pointwise[k](x)
            x = y + z
            if k < self.cfg.n_layers - 1:
                x = self._act(x)

        x = x.permute(0, 2, 1)    # (B,N,width)
        x = self.head(x)          # (B,N,Cout)
        return x.squeeze(-1) if self.cfg.out_channels == 1 else x


class FNO2d(nn.Module):
    """
    Input:
      - (B,H,W) or (B,H,W,Cin)
    Output:
      - (B,H,W) if out_channels==1 else (B,H,W,Cout)
    """
    def __init__(self, cfg: FNO2dConfig):
        super().__init__()
        self.cfg = cfg
        self._act = _activation_fn(cfg.activation)

        extra = 2 if cfg.use_grid else 0
        lifted_in = cfg.in_channels + extra

        if cfg.lift_dim is None:
            self.lift = nn.Linear(lifted_in, cfg.width)
        else:
            self.lift = nn.Sequential(nn.Linear(lifted_in, cfg.lift_dim), nn.GELU(), nn.Linear(cfg.lift_dim, cfg.width))

        self.spectral = nn.ModuleList([SpectralConv2d(cfg.width, cfg.width, cfg.modes) for _ in range(cfg.n_layers)])
        self.pointwise = nn.ModuleList([nn.Conv2d(cfg.width, cfg.width, 1) for _ in range(cfg.n_layers)])
        self.norms = nn.ModuleList([_make_norm_2d(cfg.norm, cfg.width) for _ in range(cfg.n_layers)])

        self.head = nn.Sequential(nn.Linear(cfg.width, 128), nn.GELU(), nn.Linear(128, cfg.out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(-1)  # (B,H,W,1)
        if x.ndim != 4:
            raise ValueError(f"Expected (B,H,W) or (B,H,W,C), got {tuple(x.shape)}")

        B, H, W, C = x.shape
        if C != self.cfg.in_channels:
            raise ValueError(f"Expected in_channels={self.cfg.in_channels}, got {C}")

        if self.cfg.use_grid:
            g = _grid_2d(B, H, W, x.device, self.cfg.grid_min, self.cfg.grid_max)  # (B,H,W,2)
            x = torch.cat([x, g], dim=-1)

        x = self.lift(x)                 # (B,H,W,width)
        x = x.permute(0, 3, 1, 2)        # (B,width,H,W)

        for k in range(self.cfg.n_layers):
            y = self.spectral[k](self.norms[k](x))
            z = self.pointwise[k](x)
            x = y + z
            if k < self.cfg.n_layers - 1:
                x = self._act(x)

        x = x.permute(0, 2, 3, 1)        # (B,H,W,width)
        x = self.head(x)                 # (B,H,W,Cout)
        return x.squeeze(-1) if self.cfg.out_channels == 1 else x


class FNO3d(nn.Module):
    """
    Input:
      - (B,D,H,W) or (B,D,H,W,Cin)
    Output:
      - (B,D,H,W) if out_channels==1 else (B,D,H,W,Cout)
    """
    def __init__(self, cfg: FNO3dConfig):
        super().__init__()
        self.cfg = cfg
        self._act = _activation_fn(cfg.activation)

        extra = 3 if cfg.use_grid else 0
        lifted_in = cfg.in_channels + extra

        if cfg.lift_dim is None:
            self.lift = nn.Linear(lifted_in, cfg.width)
        else:
            self.lift = nn.Sequential(nn.Linear(lifted_in, cfg.lift_dim), nn.GELU(), nn.Linear(cfg.lift_dim, cfg.width))

        self.spectral = nn.ModuleList([SpectralConv3d(cfg.width, cfg.width, cfg.modes) for _ in range(cfg.n_layers)])
        self.pointwise = nn.ModuleList([nn.Conv3d(cfg.width, cfg.width, 1) for _ in range(cfg.n_layers)])
        self.norms = nn.ModuleList([_make_norm_3d(cfg.norm, cfg.width) for _ in range(cfg.n_layers)])

        self.head = nn.Sequential(nn.Linear(cfg.width, 128), nn.GELU(), nn.Linear(128, cfg.out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = x.unsqueeze(-1)  # (B,D,H,W,1)
        if x.ndim != 5:
            raise ValueError(f"Expected (B,D,H,W) or (B,D,H,W,C), got {tuple(x.shape)}")

        B, D, H, W, C = x.shape
        if C != self.cfg.in_channels:
            raise ValueError(f"Expected in_channels={self.cfg.in_channels}, got {C}")

        if self.cfg.use_grid:
            g = _grid_3d(B, D, H, W, x.device, self.cfg.grid_min, self.cfg.grid_max)  # (B,D,H,W,3)
            x = torch.cat([x, g], dim=-1)

        x = self.lift(x)                     # (B,D,H,W,width)
        x = x.permute(0, 4, 1, 2, 3)          # (B,width,D,H,W)

        for k in range(self.cfg.n_layers):
            y = self.spectral[k](self.norms[k](x))
            z = self.pointwise[k](x)
            x = y + z
            if k < self.cfg.n_layers - 1:
                x = self._act(x)

        x = x.permute(0, 2, 3, 4, 1)          # (B,D,H,W,width)
        x = self.head(x)                      # (B,D,H,W,Cout)
        return x.squeeze(-1) if self.cfg.out_channels == 1 else x





# Factories

def build_fno1d(
    *,
    modes: int = 16,
    width: int = 64,
    n_layers: int = 4,
    in_channels: int = 1,
    out_channels: int = 1,
    lift_dim: Optional[int] = None,
    use_grid: bool = True,
    norm: NormType = "instance",
    activation: Literal["gelu", "relu", "silu"] = "gelu",
    grid_min: float = -1.0,
    grid_max: float = 1.0,
) -> FNO1d:
    cfg = FNO1dConfig(
        modes=modes,
        width=width,
        n_layers=n_layers,
        in_channels=in_channels,
        out_channels=out_channels,
        lift_dim=lift_dim,
        use_grid=use_grid,
        norm=norm,
        activation=activation,
        grid_min=grid_min,
        grid_max=grid_max,
    )
    return FNO1d(cfg)


def build_fno2d(
    *,
    modes: Tuple[int, int] = (16, 16),
    width: int = 64,
    n_layers: int = 4,
    in_channels: int = 1,
    out_channels: int = 1,
    lift_dim: Optional[int] = None,
    use_grid: bool = True,
    norm: NormType = "instance",
    activation: Literal["gelu", "relu", "silu"] = "gelu",
    grid_min: float = -1.0,
    grid_max: float = 1.0,
) -> FNO2d:
    cfg = FNO2dConfig(
        modes=modes,
        width=width,
        n_layers=n_layers,
        in_channels=in_channels,
        out_channels=out_channels,
        lift_dim=lift_dim,
        use_grid=use_grid,
        norm=norm,
        activation=activation,
        grid_min=grid_min,
        grid_max=grid_max,
    )
    return FNO2d(cfg)


def build_fno3d(
    *,
    modes: Tuple[int, int, int] = (16, 16, 16),
    width: int = 48,
    n_layers: int = 4,
    in_channels: int = 1,
    out_channels: int = 1,
    lift_dim: Optional[int] = None,
    use_grid: bool = True,
    norm: NormType = "instance",
    activation: Literal["gelu", "relu", "silu"] = "gelu",
    grid_min: float = -1.0,
    grid_max: float = 1.0,
) -> FNO3d:
    cfg = FNO3dConfig(
        modes=modes,
        width=width,
        n_layers=n_layers,
        in_channels=in_channels,
        out_channels=out_channels,
        lift_dim=lift_dim,
        use_grid=use_grid,
        norm=norm,
        activation=activation,
        grid_min=grid_min,
        grid_max=grid_max,
    )
    return FNO3d(cfg)
