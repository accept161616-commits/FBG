"""
Elasticity PINN utilities used as optional mechanical constraints in FBG-PhysNet.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict


class ElasticityPINN(nn.Module):
    """
    1D through-thickness thermo-mechanical elasticity PINN.

    Input:  (z, t)
    Output: u(z, t) — displacement

    Derived quantities (via autograd):
        ε = ∂u/∂z           (total strain)
        σ = E · (ε - ε_th - ε_lith)  (stress)

    Parameters
    ----------
    hidden_dims : list[int]
        Hidden layer widths.
    E : float
        Young's modulus [Pa].
    nu : float
        Poisson's ratio.
    alpha_CTE : float
        Coefficient of thermal expansion [1/K].
    alpha_lith : float
        Lithiation expansion coefficient (strain per unit ΔSOC).
    """

    def __init__(
        self,
        hidden_dims: list[int] | None = None,
        activation: str = "tanh",
        E: float = 1.0e9,
        nu: float = 0.3,
        alpha_CTE: float = 10.0e-6,
        alpha_lith: float = 0.05,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128, 128, 128]

        self.E = E
        self.nu = nu
        self.alpha_CTE = alpha_CTE
        self.alpha_lith = alpha_lith

        act_map = {"tanh": nn.Tanh, "silu": nn.SiLU, "gelu": nn.GELU}
        act_cls = act_map.get(activation, nn.Tanh)

        layers: list[nn.Module] = []
        d_in = 2  # (z, t)
        for h in hidden_dims:
            layers.append(nn.Linear(d_in, h))
            layers.append(act_cls())
            d_in = h
        layers.append(nn.Linear(d_in, 1))  # u(z,t)
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict displacement u(z, t)."""
        return self.net(torch.cat([z, t], dim=-1))

    @staticmethod
    def _grad(f: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.autograd.grad(
            f, x, torch.ones_like(f), create_graph=True, retain_graph=True
        )[0]

    def strain(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Total strain ε = ∂u/∂z."""
        z = z.requires_grad_(True)
        u = self.forward(z, t)
        return self._grad(u, z)

    def thermal_strain(self, delta_T: torch.Tensor) -> torch.Tensor:
        """ε_thermal = α_CTE · ΔT."""
        return self.alpha_CTE * delta_T

    def lithiation_strain(self, delta_SOC: torch.Tensor) -> torch.Tensor:
        """ε_lithiation = α_lith · ΔSOC."""
        return self.alpha_lith * delta_SOC

    def elastic_strain(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        delta_T: torch.Tensor,
        delta_SOC: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """ε_elastic = ε_total − ε_thermal − ε_lithiation."""
        eps_total = self.strain(z, t)
        eps_th = self.thermal_strain(delta_T)
        eps_el = eps_total - eps_th
        if delta_SOC is not None:
            eps_el = eps_el - self.lithiation_strain(delta_SOC)
        return eps_el

    def stress(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        delta_T: torch.Tensor,
        delta_SOC: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """σ = E · ε_elastic."""
        return self.E * self.elastic_strain(z, t, delta_T, delta_SOC)

    # -------------------------------------------------------- PDE residual
    def equilibrium_residual(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        delta_T: torch.Tensor,
        delta_SOC: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Quasi-static equilibrium: ∂σ/∂z = 0.

        In 1D through-thickness with no body forces, stress must be uniform.
        """
        z = z.requires_grad_(True)
        sigma = self.stress(z, t, delta_T, delta_SOC)
        sigma_z = self._grad(sigma, z)
        return sigma_z

    def strain_rate(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """dε/dt via autograd."""
        t = t.requires_grad_(True)
        eps = self.strain(z, t)
        return self._grad(eps, t)

    def strain_rate_penalty(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        eps_dot_max: float = 1.0e-3,
    ) -> torch.Tensor:
        """Soft penalty: max(0, |dε/dt| − ε̇_max)²."""
        eps_dot = self.strain_rate(z, t)
        violation = torch.clamp(eps_dot.abs() - eps_dot_max, min=0.0)
        return violation.pow(2).mean()

    # ---------------------------------------------------- combined loss
    def compute_pinn_loss(
        self,
        z_col: torch.Tensor,
        t_col: torch.Tensor,
        delta_T_col: torch.Tensor,
        delta_SOC_col: Optional[torch.Tensor] = None,
        z_bc: Optional[torch.Tensor] = None,
        t_bc: Optional[torch.Tensor] = None,
        u_bc: Optional[torch.Tensor] = None,
        w_eq: float = 1.0,
        w_bc: float = 10.0,
        w_rate: float = 0.01,
        eps_dot_max: float = 1.0e-3,
    ) -> Dict[str, torch.Tensor]:
        res_eq = self.equilibrium_residual(z_col, t_col, delta_T_col, delta_SOC_col)
        loss_eq = res_eq.pow(2).mean()
        loss_rate = self.strain_rate_penalty(z_col, t_col, eps_dot_max)

        total = w_eq * loss_eq + w_rate * loss_rate

        loss_bc = torch.tensor(0.0, device=z_col.device)
        if z_bc is not None and u_bc is not None:
            u_pred = self.forward(z_bc, t_bc)
            loss_bc = (u_pred - u_bc).pow(2).mean()
            total = total + w_bc * loss_bc

        return {
            "total": total,
            "equilibrium": loss_eq,
            "bc": loss_bc,
            "strain_rate": loss_rate,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_elasticity_pinn(
    num_hidden: int = 4,
    hidden_dim: int = 128,
    activation: str = "tanh",
    E: float = 1.0e9,
    alpha_CTE: float = 10.0e-6,
    alpha_lith: float = 0.05,
) -> ElasticityPINN:
    return ElasticityPINN([hidden_dim] * num_hidden, activation, E, 0.3, alpha_CTE, alpha_lith)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_elasticity_pinn().to(device)
    print(f"ElasticityPINN params: {model.count_parameters():,}")

    N = 256
    z = torch.rand(N, 1, device=device, requires_grad=True)
    t = torch.rand(N, 1, device=device, requires_grad=True)
    dT = torch.rand(N, 1, device=device) * 20.0
    u = model(z, t)
    eps = model.strain(z, t)
    sigma = model.stress(z, t, dT)
    res = model.equilibrium_residual(z, t, dT)
    print(f"u: {u.shape}, ε: {eps.shape}, σ: {sigma.shape}, res: {res.shape}")
    print("ElasticityPINN OK")
