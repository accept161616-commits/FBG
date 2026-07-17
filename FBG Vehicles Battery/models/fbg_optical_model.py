"""
Fibre Bragg grating optical coupling model for FBG-PhysNet.

I encode the first-principles relation
    Δλ_B / λ_B = K_ε ε + K_T ΔT
which defines the underdetermined measurement manifold we constrain with ECTM physics.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple


class FBGOpticalModel(nn.Module):
    """
    Differentiable FBG sensor model.

    Forward mode:  (ΔT, Δε) → Δλ
    Inverse mode:  Δλ → (ΔT, Δε)  [underdetermined — requires AI]
    Consistency:   check |Δλ − K_ε·Δε − K_T·ΔT·λ_B|

    Parameters
    ----------
    lambda_B : float
        Bragg wavelength [m].  Default 1550e-9.
    p_e : float
        Effective photoelastic constant.
    alpha_f : float
        Thermal expansion coefficient of fiber [1/K].
    xi : float
        Thermo-optic coefficient [1/K].
    noise_std : float
        Gaussian measurement noise standard deviation on Δλ [m].
    """

    def __init__(
        self,
        lambda_B: float = 1550.0e-9,
        p_e: float = 0.22,
        alpha_f: float = 0.55e-6,
        xi: float = 6.67e-6,
        noise_std: float = 1.0e-12,
        K_epsilon: Optional[float] = None,
        K_T: Optional[float] = None,
    ):
        super().__init__()
        self.register_buffer("lambda_B", torch.tensor(lambda_B))
        self.register_buffer(
            "K_epsilon",
            torch.tensor(K_epsilon if K_epsilon is not None else (1.0 - p_e)),
        )
        self.register_buffer(
            "K_T",
            torch.tensor(K_T if K_T is not None else (alpha_f + xi)),
        )
        self._k_mode = "override" if (K_epsilon is not None or K_T is not None) else "derived"
        self.noise_std = noise_std
        self.p_e = p_e
        self.alpha_f = alpha_f
        self.xi = xi

    # ---------------------------------------------------------- forward model
    def wavelength_shift(
        self,
        delta_T: torch.Tensor,
        delta_epsilon: torch.Tensor,
        add_noise: bool = False,
    ) -> torch.Tensor:
        """
        Compute Δλ from (ΔT, Δε).

        Δλ = λ_B · [K_ε · Δε + K_T · ΔT]

        Parameters
        ----------
        delta_T : (N, 1) or (N,)
            Temperature change from reference [K].
        delta_epsilon : (N, 1) or (N,)
            Mechanical strain change [dimensionless].
        add_noise : bool
            Whether to add Gaussian measurement noise.

        Returns
        -------
        delta_lambda : same shape
            Wavelength shift [m].
        """
        dl = self.lambda_B * (
            self.K_epsilon * delta_epsilon + self.K_T * delta_T
        )
        if add_noise and self.noise_std > 0:
            dl = dl + torch.randn_like(dl) * self.noise_std
        return dl

    def relative_shift(
        self, delta_T: torch.Tensor, delta_epsilon: torch.Tensor,
    ) -> torch.Tensor:
        """Δλ/λ_B = K_ε · Δε + K_T · ΔT (dimensionless)."""
        return self.K_epsilon * delta_epsilon + self.K_T * delta_T

    # ------------------------------------------------ consistency residual
    def consistency_residual(
        self,
        delta_lambda: torch.Tensor,
        T_hat: torch.Tensor,
        epsilon_hat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Physics consistency residual:
            r = Δλ/λ_B − K_ε·ε̂ − K_T·T̂

        This is the core constraint for the DynOptic-RWKV loss function.
        Should be driven to zero by training.
        """
        predicted_shift = self.K_epsilon * epsilon_hat + self.K_T * T_hat
        measured_shift = delta_lambda / self.lambda_B
        return measured_shift - predicted_shift

    def consistency_loss(
        self,
        delta_lambda: torch.Tensor,
        T_hat: torch.Tensor,
        epsilon_hat: torch.Tensor,
    ) -> torch.Tensor:
        """MSE of FBG consistency residual."""
        res = self.consistency_residual(delta_lambda, T_hat, epsilon_hat)
        return res.pow(2).mean()

    # ------------------------------------------------ decomposition helpers
    def thermal_contribution(self, delta_T: torch.Tensor) -> torch.Tensor:
        """Thermal part of Δλ:  λ_B · K_T · ΔT."""
        return self.lambda_B * self.K_T * delta_T

    def strain_contribution(self, delta_epsilon: torch.Tensor) -> torch.Tensor:
        """Strain part of Δλ:  λ_B · K_ε · Δε."""
        return self.lambda_B * self.K_epsilon * delta_epsilon

    def cross_talk_error(
        self,
        T_true: torch.Tensor,
        T_hat: torch.Tensor,
        epsilon_true: torch.Tensor,
        epsilon_hat: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute cross-talk metrics.

        Cross-talk occurs when strain error leaks into temperature estimate
        and vice versa.  Defined as:
            CT_T = |K_ε · (ε̂ − ε*)| / |K_T · ΔT* + K_ε · Δε*|
            CT_ε = |K_T · (T̂ − T*)| / |K_T · ΔT* + K_ε · Δε*|
        """
        total_signal = (
            self.K_T * T_true.abs() + self.K_epsilon * epsilon_true.abs()
        ).clamp(min=1e-12)

        ct_T = (self.K_epsilon * (epsilon_hat - epsilon_true).abs() / total_signal).mean()
        ct_eps = (self.K_T * (T_hat - T_true).abs() / total_signal).mean()

        return {"cross_talk_T": ct_T, "cross_talk_epsilon": ct_eps}

    # -------------------------------------------------- sensitivity analysis
    def sensitivity_ratio(self) -> float:
        """
        Ratio of thermal to strain sensitivity.
        Indicates how much harder thermal decoupling is relative to strain.
        For typical silica FBG: K_T/K_ε ≈ 9.3e-6, meaning strain dominates.
        """
        return (self.K_T / self.K_epsilon).item()

    def info(self) -> str:
        return (
            f"FBG Optical Model\n"
            f"  λ_B = {self.lambda_B.item() * 1e9:.1f} nm\n"
            f"  K_ε = {self.K_epsilon.item():.4f} (strain sensitivity)\n"
            f"  K_T = {self.K_T.item():.2e} 1/K (thermal sensitivity)\n"
            f"  K mode: {self._k_mode} (derived from p_e/α_f/ξ or override from config)\n"
            f"  K_T/K_ε = {self.sensitivity_ratio():.2e}\n"
            f"  noise σ = {self.noise_std:.2e} m\n"
            f"  p_e = {self.p_e}, α_f = {self.alpha_f}, ξ = {self.xi}"
        )


if __name__ == "__main__":
    fbg = FBGOpticalModel()
    print(fbg.info())

    N = 1000
    dT = torch.randn(N, 1) * 10.0        # ±10 K
    deps = torch.randn(N, 1) * 1e-4       # ±100 με

    dl = fbg.wavelength_shift(dT, deps, add_noise=True)
    print(f"\nΔλ range: [{dl.min().item()*1e12:.2f}, {dl.max().item()*1e12:.2f}] pm")
    print(f"Δλ/λ_B range: [{(dl/fbg.lambda_B).min().item():.2e}, {(dl/fbg.lambda_B).max().item():.2e}]")

    res = fbg.consistency_residual(dl, dT, deps)
    print(f"Consistency residual (should be ~noise): {res.abs().mean().item():.2e}")

    ct = fbg.cross_talk_error(dT, dT + 0.1, deps, deps + 1e-6)
    print(f"Cross-talk T: {ct['cross_talk_T'].item():.4f}")
    print(f"Cross-talk ε: {ct['cross_talk_epsilon'].item():.4f}")
    print("FBGOpticalModel OK")
