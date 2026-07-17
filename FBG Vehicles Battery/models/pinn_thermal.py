"""
Transient heat-conduction PINN residual helpers for FBG-PhysNet.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Tuple


class ThermalPINN(nn.Module):
    """
    1D transient heat conduction PINN for battery through-thickness.

    Parameters
    ----------
    hidden_dims : list[int]
        Hidden layer widths.  Default: [128]*5.
    activation : str
        Activation: 'tanh' | 'silu' | 'gelu'.
    rho_Cp : float
        Volumetric heat capacity ρCp [J/(m³·K)].
    k : float
        Thermal conductivity [W/(m·K)].
    """

    def __init__(
        self,
        hidden_dims: list[int] | None = None,
        activation: str = "tanh",
        rho_Cp: float = 2.5e6,
        k: float = 1.0,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128, 128, 128, 128]

        self.rho_Cp = rho_Cp
        self.k = k
        self.alpha = k / rho_Cp

        act_map = {"tanh": nn.Tanh, "silu": nn.SiLU, "gelu": nn.GELU}
        act_cls = act_map.get(activation, nn.Tanh)

        layers: list[nn.Module] = []
        d_in = 2  # (z, t)
        for h in hidden_dims:
            layers.append(nn.Linear(d_in, h))
            layers.append(act_cls())
            d_in = h
        layers.append(nn.Linear(d_in, 1))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict temperature T(z, t).  Inputs shape: (N, 1) each."""
        return self.net(torch.cat([z, t], dim=-1))

    # ---------------------------------------------------------------- autograd
    @staticmethod
    def _grad(f: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.autograd.grad(
            f, x, torch.ones_like(f), create_graph=True, retain_graph=True
        )[0]

    # ------------------------------------------------------------ PDE residual
    def pde_residual(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        Q: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute ρCp ∂T/∂t − k ∂²T/∂z² − Q.

        Returns tensor of per-point residuals (should → 0).
        """
        z = z.requires_grad_(True)
        t = t.requires_grad_(True)
        T = self.forward(z, t)

        T_t = self._grad(T, t)
        T_z = self._grad(T, z)
        T_zz = self._grad(T_z, z)

        residual = self.rho_Cp * T_t - self.k * T_zz
        if Q is not None:
            residual = residual - Q
        return residual

    # --------------------------------------------------------- Robin BC residual
    def robin_residual(
        self,
        z_surf: torch.Tensor,
        t: torch.Tensor,
        T_inf: float,
        h_conv: float,
        sign: float = -1.0,
    ) -> torch.Tensor:
        """
        Robin BC: -k ∂T/∂z = h(T − T∞) at z = 0 (sign=-1) or z = L (sign=+1).

        sign = -1 for z = 0 (outward normal in -z direction)
        sign = +1 for z = L (outward normal in +z direction)
        """
        z_surf = z_surf.requires_grad_(True)
        t = t.requires_grad_(True)
        T = self.forward(z_surf, t)
        T_z = self._grad(T, z_surf)
        return sign * self.k * T_z + h_conv * (T - T_inf)

    # --------------------------------------------------------- IC residual
    def ic_residual(
        self, z: torch.Tensor, T0: float,
    ) -> torch.Tensor:
        """T(z, 0) = T0."""
        t0 = torch.zeros_like(z)
        T_pred = self.forward(z, t0)
        return T_pred - T0

    # --------------------------------------------------------- combined loss
    def compute_pinn_loss(
        self,
        z_col: torch.Tensor,
        t_col: torch.Tensor,
        Q_col: Optional[torch.Tensor],
        z_bc0: torch.Tensor,
        z_bcL: torch.Tensor,
        t_bc: torch.Tensor,
        T_inf: float = 298.15,
        h_conv: float = 10.0,
        z_ic: Optional[torch.Tensor] = None,
        T0: float = 298.15,
        w_pde: float = 1.0,
        w_bc: float = 10.0,
        w_ic: float = 10.0,
    ) -> Dict[str, torch.Tensor]:
        """Compute weighted PINN losses."""
        res_pde = self.pde_residual(z_col, t_col, Q_col)
        loss_pde = res_pde.pow(2).mean()

        res_bc0 = self.robin_residual(z_bc0, t_bc, T_inf, h_conv, sign=-1.0)
        res_bcL = self.robin_residual(z_bcL, t_bc, T_inf, h_conv, sign=+1.0)
        loss_bc = (res_bc0.pow(2).mean() + res_bcL.pow(2).mean()) / 2.0

        total = w_pde * loss_pde + w_bc * loss_bc

        loss_ic = torch.tensor(0.0, device=z_col.device)
        if z_ic is not None:
            res_ic = self.ic_residual(z_ic, T0)
            loss_ic = res_ic.pow(2).mean()
            total = total + w_ic * loss_ic

        return {"total": total, "pde": loss_pde, "bc": loss_bc, "ic": loss_ic}

    def compute_heat_flux(
        self, z: torch.Tensor, t: torch.Tensor,
    ) -> torch.Tensor:
        """q = -k ∂T/∂z."""
        z = z.requires_grad_(True)
        T = self.forward(z, t)
        T_z = self._grad(T, z)
        return -self.k * T_z

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_thermal_pinn(
    num_hidden: int = 5,
    hidden_dim: int = 128,
    activation: str = "tanh",
    rho_Cp: float = 2.5e6,
    k: float = 1.0,
) -> ThermalPINN:
    return ThermalPINN([hidden_dim] * num_hidden, activation, rho_Cp, k)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_thermal_pinn().to(device)
    print(f"ThermalPINN params: {model.count_parameters():,}")

    N = 256
    z = torch.rand(N, 1, device=device, requires_grad=True)
    t = torch.rand(N, 1, device=device, requires_grad=True)
    T = model(z, t)
    print(f"T shape: {T.shape}")
    res = model.pde_residual(z, t)
    print(f"PDE residual shape: {res.shape}")
    print("ThermalPINN OK")
