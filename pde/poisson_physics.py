import torch
from .base import BasePDE

class Poisson1DPhysics(BasePDE):

    def __init__(self, bc_type: str, sign: str, L: float, N: int):
        self.bc_type = bc_type
        self.sign = sign
        self.L = L
        self.N = N
        self.dx = 2 * L / (N - 1)

    def _second_derivative(self, u):

        if self.bc_type == "periodic":
            u_ip1 = torch.roll(u, -1, -1)
            u_im1 = torch.roll(u,  1, -1)
            return (u_ip1 - 2*u + u_im1) / (self.dx**2)

        elif self.bc_type == "dirichlet":
            u_ip1 = u[..., 2:]
            u_i   = u[..., 1:-1]
            u_im1 = u[..., :-2]
            return (u_ip1 - 2*u_i + u_im1) / (self.dx**2)

        else:
            raise ValueError("Unknown bc_type")

    def residual(self, f, u):

        if u.ndim == 3:
            u = u.squeeze(-1)
        if f.ndim == 3:
            f = f.squeeze(-1)

        if self.bc_type == "periodic":
            u_xx = self._second_derivative(u)
            if self.sign == "standard":
                return -u_xx - f
            else:
                return  u_xx - f

        else:
            u_xx = self._second_derivative(u)
            f_in = f[..., 1:-1]

            if self.sign == "standard":
                return -u_xx - f_in
            else:
                return  u_xx - f_in
