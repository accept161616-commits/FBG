"""
Battery heat-generation helpers for FBG-PhysNet.

I approximate electrochemical volumetric heat Q_gen for Q-FiLM conditioning
and physics residuals.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional


class BatteryHeatSource(nn.Module):
    """
    Computes battery volumetric heat generation Q(t) given current profile I(t).

    This is a **physics model** (no trainable parameters by default) that
    can be called differentiably within a PyTorch computation graph.

    Parameters
    ----------
    Q_cap : float
        Battery capacity [Ah].
    R0 : float
        Reference internal resistance at T_ref [Ohm].
    Ea : float
        Activation energy for resistance [J/mol].
    T_ref : float
        Reference temperature [K].
    volume : float
        Cell volume [m³], for converting W to W/m³.
    dUdT : float
        Entropic coefficient ∂U_OCV/∂T [V/K].  Typical: −0.0005 to +0.001.
    ocv_coeffs : tuple
        Polynomial coefficients (a5, a4, a3, a2, a1, a0) for OCV(SOC).
    """

    R_GAS = 8.314  # J/(mol·K)

    def __init__(
        self,
        Q_cap: float = 50.0,
        R0: float = 0.02,
        Ea: float = 20_000.0,
        T_ref: float = 298.15,
        volume: float = 2.0e-4,
        dUdT: float = -3.0e-4,
        ocv_coeffs: tuple = (
            -3.5, 12.0, -15.8, 10.2, -3.5, 3.4
        ),
    ):
        super().__init__()
        self.Q_cap = Q_cap
        self.register_buffer("R0", torch.tensor(R0))
        self.register_buffer("Ea", torch.tensor(Ea))
        self.register_buffer("T_ref", torch.tensor(T_ref))
        self.volume = volume
        self.dUdT = dUdT
        self.register_buffer(
            "ocv_coeffs", torch.tensor(ocv_coeffs, dtype=torch.float32)
        )

    # --------------------------------------------------------- OCV model
    def ocv(self, soc: torch.Tensor) -> torch.Tensor:
        """Open-circuit voltage U_OCV(SOC).  Polynomial model."""
        soc = soc.clamp(0.0, 1.0)
        c = self.ocv_coeffs
        powers = torch.stack(
            [soc ** (len(c) - 1 - i) for i in range(len(c))], dim=-1
        )
        return (powers * c).sum(dim=-1, keepdim=True)

    # ------------------------------------------------- internal resistance
    def internal_resistance(self, T: torch.Tensor) -> torch.Tensor:
        """R_int(T) = R₀ · exp[Ea/Rg · (1/T − 1/T_ref)]."""
        inv_T = 1.0 / T.clamp(min=250.0)
        inv_Tref = 1.0 / self.T_ref
        return self.R0 * torch.exp(self.Ea / self.R_GAS * (inv_T - inv_Tref))

    # ------------------------------------------------ heat components
    def ohmic_heat(
        self, I: torch.Tensor, T: torch.Tensor,
    ) -> torch.Tensor:
        """Q_ohm = I² · R_int(T)  [W]."""
        R = self.internal_resistance(T)
        return I.pow(2) * R

    def reaction_heat(
        self, I: torch.Tensor, V: torch.Tensor, soc: torch.Tensor,
    ) -> torch.Tensor:
        """Q_rxn = I · η = I · (V − U_OCV).  [W]."""
        U = self.ocv(soc)
        eta = V - U
        return I * eta

    def reversible_heat(
        self, I: torch.Tensor, T: torch.Tensor,
    ) -> torch.Tensor:
        """Q_rev = I · T · ∂U_OCV/∂T  [W]."""
        return I * T * self.dUdT

    def total_heat_power(
        self,
        I: torch.Tensor,
        T: torch.Tensor,
        V: Optional[torch.Tensor] = None,
        soc: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all heat components and total [W].

        For simplified mode (V and soc not given), uses only ohmic heating.
        """
        Q_ohm = self.ohmic_heat(I, T)

        Q_rxn = torch.zeros_like(Q_ohm)
        if V is not None and soc is not None:
            Q_rxn = self.reaction_heat(I, V, soc)

        Q_rev = self.reversible_heat(I, T)
        Q_total = Q_ohm + Q_rxn + Q_rev

        return {
            "Q_total": Q_total,
            "Q_ohm": Q_ohm,
            "Q_rxn": Q_rxn,
            "Q_rev": Q_rev,
        }

    def volumetric_heat(
        self, I: torch.Tensor, T: torch.Tensor, **kwargs,
    ) -> torch.Tensor:
        """Q_vol = Q_total / volume [W/m³]."""
        hq = self.total_heat_power(I, T, **kwargs)
        return hq["Q_total"] / self.volume

    # --------------------------------------------- SOC integration
    def soc_derivative(self, I: torch.Tensor) -> torch.Tensor:
        """dSOC/dt = −I / (3600 · Q_cap)."""
        return -I / (3600.0 * self.Q_cap)

    def integrate_soc(
        self, I_profile: torch.Tensor, dt: float, soc0: float = 0.8,
    ) -> torch.Tensor:
        """
        Simple Euler integration of SOC from current profile.

        Parameters
        ----------
        I_profile : (T,) or (T, 1)
            Current profile [A].
        dt : float
            Time step [s].
        soc0 : float
            Initial SOC.

        Returns
        -------
        soc : (T,) or (T, 1)
        """
        I = I_profile.view(-1)
        dsoc_dt = -I / (3600.0 * self.Q_cap)
        soc = torch.zeros_like(I)
        soc[0] = soc0
        for i in range(1, len(I)):
            soc[i] = (soc[i - 1] + dsoc_dt[i - 1] * dt).clamp(0.0, 1.0)
        return soc.view_as(I_profile)

    def simplified_voltage(
        self, I: torch.Tensor, T: torch.Tensor, soc: torch.Tensor,
    ) -> torch.Tensor:
        """V = U_OCV(SOC) + I · R_int(T)."""
        R = self.internal_resistance(T)
        U = self.ocv(soc)
        return U + I * R


if __name__ == "__main__":
    model = BatteryHeatSource()
    T_steps = 100
    I = torch.randn(T_steps, 1) * 50.0  # random current ±50 A
    T = torch.full((T_steps, 1), 298.15)

    soc = model.integrate_soc(I, dt=1.0, soc0=0.8)
    V = model.simplified_voltage(I, T, soc)
    hq = model.total_heat_power(I, T, V, soc)

    print(f"Q_total range: [{hq['Q_total'].min():.2f}, {hq['Q_total'].max():.2f}] W")
    print(f"Q_ohm max: {hq['Q_ohm'].max():.2f} W")
    print(f"SOC range: [{soc.min():.4f}, {soc.max():.4f}]")
    print(f"Voltage range: [{V.min():.3f}, {V.max():.3f}] V")
    print("BatteryHeatSource OK")
