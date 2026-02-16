import torch
from .base import BasePDE

def darcy_discrete_residual_1d(a, u, f, L=1.0):
    N = a.shape[-1]
    dx = L / (N - 1)

    a_half = 2.0 * a[..., :-1] * a[..., 1:] / (a[..., :-1] + a[..., 1:] + 1e-12)

    a_left  = a_half[..., 0:N-2]
    a_right = a_half[..., 1:N-1]

    u_im1 = u[..., 0:N-2]
    u_i   = u[..., 1:N-1]
    u_ip1 = u[..., 2:N]

    Au = a_left * (u_i - u_im1) + a_right * (u_i - u_ip1)

    f_in = f[..., 1:N-1]
    return Au - f_in * (dx * dx)


class Darcy1DPhysics(BasePDE):

    def __init__(self, L=1.0):
        self.L = L

    def residual(self, a, u):
        if u.ndim == 3:
            u = u.squeeze(-1)
        if a.ndim == 3:
            a = a.squeeze(-1)

        f = torch.ones_like(a)
        return darcy_discrete_residual_1d(a, u, f, L=self.L)
