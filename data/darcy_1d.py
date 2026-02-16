from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import math
import torch
from torch.utils.data import Dataset
from .base import BaseDataset


# ============================================================
# ----------------- PRIOR SAMPLING ---------------------------
# ============================================================

def sample_neumann_gaussian_1d(
    x_unit: torch.Tensor,
    K: int,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    g ~ N(0, (-Δ + 9I)^(-2)) truncated to K cosine modes.
    """
    device, dtype = x_unit.device, x_unit.dtype
    N = x_unit.numel()

    k = torch.arange(0, K + 1, device=device, dtype=dtype)
    lam = (k * math.pi) ** 2
    sqrt_sigma = torch.sqrt((lam + 9.0) ** (-2))

    phi0 = torch.ones((1, N), device=device, dtype=dtype)

    if K >= 1:
        kk = k[1:].view(-1, 1)
        phik = math.sqrt(2.0) * torch.cos(kk * math.pi * x_unit.view(1, -1))
        Phi = torch.cat([phi0, phik], dim=0)
    else:
        Phi = phi0

    xi = torch.randn((K + 1,), device=device, dtype=dtype, generator=generator)
    g = (sqrt_sigma * xi).view(1, -1) @ Phi

    return g.view(-1)


def sample_rbf_gp_1d(
    x_unit: torch.Tensor,
    *,
    length_scale: float,
    sigma2: float = 0.1,
    jitter: float = 1e-6,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    g ~ GP(0, k),  k(x,y) = sigma2 * exp(-(x-y)^2 / length_scale^2)
    """
    device, dtype = x_unit.device, x_unit.dtype

    x = x_unit.view(-1, 1)
    d2 = (x - x.T).pow(2)

    Kmat = sigma2 * torch.exp(-d2 / (length_scale ** 2))
    Kmat = Kmat + jitter * torch.eye(Kmat.shape[0], device=device, dtype=dtype)

    L = torch.linalg.cholesky(Kmat)
    z = torch.randn((x_unit.numel(),), device=device, dtype=dtype, generator=generator)

    return L @ z


def psi_pushforward(g: torch.Tensor) -> torch.Tensor:
    """
    Binary coefficient map: 12 if g >= 0 else 3
    """
    return torch.where(
        g >= 0,
        torch.full_like(g, 12.0),
        torch.full_like(g, 3.0),
    )


# ============================================================
# ----------------- SOLVER ----------------------------------
# ============================================================

def solve_darcy_1d_fd(
    a: torch.Tensor,
    f: torch.Tensor,
    L: float = 1.0,
) -> torch.Tensor:
    """
    Solve -(a u_x)_x = f on [0,L] with u(0)=u(L)=0
    using finite differences and harmonic means.
    """
    device, dtype = a.device, a.dtype
    N = a.numel()
    dx = L / (N - 1)

    a_half = 2.0 * a[:-1] * a[1:] / (a[:-1] + a[1:] + 1e-12)
    n = N - 2

    if n <= 0:
        return torch.zeros((N,), device=device, dtype=dtype)

    lower = -a_half[0:n-1]
    upper = -a_half[1:n]
    main  = (a_half[0:n] + a_half[1:n+1])
    rhs = f[1:-1] * dx * dx

    c = torch.empty((n - 1,), device=device, dtype=dtype)
    d = torch.empty((n,), device=device, dtype=dtype)

    c[0] = upper[0] / main[0]
    d[0] = rhs[0] / main[0]

    for i in range(1, n - 1):
        denom = main[i] - lower[i - 1] * c[i - 1]
        c[i] = upper[i] / denom
        d[i] = (rhs[i] - lower[i - 1] * d[i - 1]) / denom

    denom_last = main[n - 1] - lower[n - 2] * c[n - 2]
    d[n - 1] = (rhs[n - 1] - lower[n - 2] * d[n - 2]) / denom_last

    u_in = torch.empty((n,), device=device, dtype=dtype)
    u_in[n - 1] = d[n - 1]

    for i in range(n - 2, -1, -1):
        u_in[i] = d[i] - c[i] * u_in[i + 1]

    u = torch.zeros((N,), device=device, dtype=dtype)
    u[1:-1] = u_in

    return u


# ============================================================
# ----------------- DOWNSAMPLING -----------------------------
# ============================================================

def downsample_1d(
    t: torch.Tensor,
    N_target: int,
) -> torch.Tensor:
    """
    Uniform index-based downsampling along last dimension.
    Supports (..., N) tensors.
    """
    N = t.shape[-1]

    if N_target == N:
        return t

    idx = torch.linspace(
        0,
        N - 1,
        N_target,
        device=t.device,
    ).round().long()

    return t.index_select(-1, idx)


# ============================================================
# ----------------- DATASET CONFIG ---------------------------
# ============================================================

@dataclass
class Darcy1DConfig:
    num_samples: int = 1024
    N: int = 1024
    N_target: Optional[int] = None
    L: float = 1.0
    device: str = "cpu"
    seed: int = 0

    # Prior
    prior: str = "neumann"  # "neumann" or "rbf"

    # Neumann params
    K: int = 128

    # RBF GP params
    sigma2: float = 0.1
    length_scale_id: float = 0.1
    length_scale_ood: float = 0.05
    gp_jitter: float = 1e-6

    # Shift control
    ood: bool = False


# ============================================================
# ----------------- DATASET CLASS ----------------------------
# ============================================================

class Darcy1DDataset(BaseDataset):

    def __init__(self, cfg: Darcy1DConfig):

        self.cfg = cfg
        device = torch.device(cfg.device)

        gen = torch.Generator(device=device)
        gen.manual_seed(cfg.seed)

        x = torch.linspace(0.0, cfg.L, cfg.N, device=device)
        x_unit = x / cfg.L
        f = torch.ones_like(x)

        A = torch.empty((cfg.num_samples, cfg.N), device=device)
        U = torch.empty((cfg.num_samples, cfg.N), device=device)

        for s in range(cfg.num_samples):

            # -------- PRIOR SELECTION --------
            if cfg.prior == "neumann":

                g = sample_neumann_gaussian_1d(
                    x_unit,
                    cfg.K,
                    generator=gen,
                )

            elif cfg.prior == "rbf":

                length_scale = (
                    cfg.length_scale_ood
                    if cfg.ood
                    else cfg.length_scale_id
                )

                g = sample_rbf_gp_1d(
                    x_unit,
                    length_scale=length_scale,
                    sigma2=cfg.sigma2,
                    jitter=cfg.gp_jitter,
                    generator=gen,
                )

            else:
                raise ValueError("Unknown prior type")

            a = psi_pushforward(g)

            u = solve_darcy_1d_fd(
                a.double(),
                f.double(),
                L=cfg.L,
            ).float()

            A[s] = a
            U[s] = u

        # downsampling
        if cfg.N_target is not None and cfg.N_target != cfg.N:
            A = downsample_1d(A, cfg.N_target)
            U = downsample_1d(U, cfg.N_target)

        self.inputs = A
        self.targets = U

    def __len__(self):
        return self.inputs.shape[0]

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]

    def get_metadata(self):
        return vars(self.cfg)
