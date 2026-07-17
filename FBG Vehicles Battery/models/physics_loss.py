"""
Nine-term physics-informed loss for FBG-PhysNet.

I enforce Bragg optical consistency, lumped heat conduction, energy balance,
strain-rate and yield feasibility, SOC feasibility, temporal smoothing and
Tikhonov regularisation on the dual-branch outputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class PhysicsLoss(nn.Module):
    """
    Collection of physics-informed loss functions for DynOptic-RWKV.

    Parameters
    ----------
    K_epsilon : float
        FBG strain sensitivity (1 − p_e).
    K_T : float
        FBG thermal sensitivity (α_f + ξ) [1/K].
    lambda_B : float
        Bragg wavelength [m].
    rho_Cp : float
        Volumetric heat capacity [J/(m³·K)].
    k_thermal : float
        Thermal conductivity [W/(m·K)].
    alpha_CTE : float
        Coefficient of thermal expansion [1/K].
    h_conv : float
        Convective heat transfer coefficient [W/(m²·K)].
    T_ambient : float
        Ambient temperature [K].
    epsilon_dot_max : float
        Maximum allowable strain rate [1/s].
    epsilon_yield : float
        Yield strain limit (material property).
    dt : float
        Time step between consecutive samples [s].
    """

    def __init__(
        self,
        K_epsilon: float = 0.78,
        K_T: float = 7.22e-6,
        lambda_B: float = 1550.0e-9,
        noise_std: float = 1.0e-12,
        rho_Cp: float = 2.5e6,
        k_thermal: float = 1.0,
        alpha_CTE: float = 10.0e-6,
        h_conv: float = 10.0,
        T_ambient: float = 298.15,
        epsilon_dot_max: float = 1.0e-3,
        epsilon_yield: float = 0.02,
        A_over_V: float = 200.0,
        dt: float = 0.001,
        min_sigma_rel: float = 1e-6,
        temperature_representation: str = "deltaT",  # "deltaT" | "absoluteT"
    ):
        super().__init__()
        self.register_buffer("K_epsilon", torch.tensor(K_epsilon))
        self.register_buffer("K_T", torch.tensor(K_T))
        self.register_buffer("lambda_B", torch.tensor(lambda_B))
        self.noise_std = max(noise_std, 1e-15)
        # σ_λ [m] and σ_rel = σ_λ/λ_B [dimensionless]; χ² uses σ_rel (residual is Δλ/λ_B)
        self.register_buffer("sigma_rel", torch.tensor(max(self.noise_std / lambda_B, min_sigma_rel), dtype=torch.float32))
        self.rho_Cp = rho_Cp
        self.k_thermal = k_thermal
        self.alpha_CTE = alpha_CTE
        self.h_conv = h_conv
        self.T_ambient = T_ambient
        self.epsilon_dot_max = epsilon_dot_max
        self.epsilon_yield = epsilon_yield
        self.A_over_V = A_over_V
        self.dt = dt
        self.min_sigma_rel = min_sigma_rel
        # Canonical tokens "absolute" | "delta" to avoid silent string typos
        tr = str(temperature_representation).strip().lower()
        if tr in ("absolutet", "absolute", "abs", "kelvin", "k"):
            tr = "absolute"
        else:
            tr = "delta"
        self.temperature_representation = tr

    def fbg_noise_info(self) -> str:
        """Return FBG χ² whitening info (σ_λ vs σ_rel); χ² uses σ_rel (residual is Δλ/λ_B)."""
        return (
            f"FBG χ² whitening: σ_λ={self.noise_std:.2e} m, "
            f"σ_rel=σ_λ/λ_B={self.sigma_rel.item():.2e} (used for dimensionless residual)"
        )

    def physics_params_info(self) -> str:
        """Return PhysicsLoss actual values for startup self-check (config → model)."""
        return (
            f"PhysicsLoss (actual values):\n"
            f"  ρCp={self.rho_Cp:.2e}, h_conv={self.h_conv}, T_amb={self.T_ambient}, "
            f"α_CTE={self.alpha_CTE:.2e}\n"
            f"  ε̇_max={self.epsilon_dot_max:.2e}, ε_yield={self.epsilon_yield}\n"
            f"  A/V={self.A_over_V:.1f} m⁻¹ (lumped geometry), k_thermal={self.k_thermal} (stored; lumped PDE uses ρCp, h)\n"
            f"  dt={self.dt:.4f} s\n"
            f"  FBG: σ_rel={self.sigma_rel.item():.2e}, min_sigma_rel={self.min_sigma_rel:.2e} (both dimensionless; min≤σ_rel)"
        )

    # -------------------------------------------------------- 1. FBG consistency
    def fbg_consistency_loss(
        self,
        delta_lambda: torch.Tensor,
        T_hat: torch.Tensor,
        epsilon_hat: torch.Tensor,
        use_huber: bool = False,
    ) -> torch.Tensor:
        """
        FBG coupling: Δλ/λ_B = K_ε·ε̂ + K_T·T̂.

        Uses noise-whitened χ² with σ_rel (relative shift noise):
            residual = Δλ/λ_B − (K_ε·ε̂ + K_T·T̂)
            σ_rel = σ_λ / λ_B  [dimensionless]
            L_FBG = E[(residual / σ_rel)²] or Huber(residual/σ_rel)

        residual ≈ σ_rel → loss ≈ 1 (noise limit). residual < σ_rel → loss < 1.
        use_huber=True: robust to outliers (0.1% 100 pm spikes).
        Buffers use .to(x.device) to avoid MPS/CPU device mixing.
        """
        dev = delta_lambda.device
        lamB = self.lambda_B.to(dev)
        K_eps = self.K_epsilon.to(dev)
        K_T = self.K_T.to(dev)
        sigma_rel = self.sigma_rel.to(dev).to(delta_lambda.dtype)
        sigma_rel = torch.clamp(sigma_rel, min=self.min_sigma_rel)
        relative_shift = delta_lambda / lamB
        predicted = K_eps * epsilon_hat + K_T * T_hat
        residual = relative_shift - predicted
        whitened = (residual / sigma_rel).to(torch.float32)  # AMP robustness: avoid fp16 overflow
        if use_huber:
            # Huber: quadratic for |x|<=1, linear for |x|>1; robust to outliers
            return F.huber_loss(whitened, torch.zeros_like(whitened), delta=1.0, reduction="mean")
        return whitened.pow(2).mean()

    # -------------------------------------------------------- 2. Lumped thermal dynamics (0D, temporal)
    def heat_pde_loss(
        self,
        T_hat: torch.Tensor,
        Q: torch.Tensor,
        return_residual: bool = False,
    ):
        """
        Lumped 0D thermal dynamics: ρCp·dT/dt = Q − h·(A/V)·ΔT  (T_hat = ΔT).

        Finite-difference in time; trapezoidal mid-point for Q and T.
        """
        dt = torch.as_tensor(self.dt, device=T_hat.device, dtype=T_hat.dtype)
        dT_dt = (T_hat[:, 1:] - T_hat[:, :-1]) / dt
        Q_mid = 0.5 * (Q[:, 1:] + Q[:, :-1])
        T_mid = 0.5 * (T_hat[:, 1:] + T_hat[:, :-1])

        cooling = self.h_conv * T_mid * self.A_over_V
        residual = self.rho_Cp * dT_dt - Q_mid + cooling
        if return_residual:
            return residual
        return residual.pow(2).mean()

    # -------------------------------------------------------- 3. Strain rate bound
    def strain_rate_loss(
        self,
        epsilon_hat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Soft penalty: max(0, |dε̂/dt| − ε̇_max)²
        """
        dt = torch.as_tensor(self.dt, device=epsilon_hat.device, dtype=epsilon_hat.dtype)
        deps_dt = (epsilon_hat[:, 1:] - epsilon_hat[:, :-1]) / dt
        violation = torch.clamp(deps_dt.abs() - self.epsilon_dot_max, min=0.0)
        return violation.pow(2).mean()

    # -------------------------------------------------------- 4. Energy conservation
    def energy_conservation_loss(
        self,
        T_hat: torch.Tensor,
        Q: torch.Tensor,
        return_residual: bool = False,
    ):
        """
        Global energy balance over window [0, T]:
            ∫Q dt = ρCp·(ΔT_final − ΔT_initial) + (h·A/V)·∫ΔT dt

        Uses trapezoidal / mid-point (same as PDE) for consistency.
        """
        dt = torch.as_tensor(self.dt, device=T_hat.device, dtype=T_hat.dtype)
        Q_mid = 0.5 * (Q[:, 1:] + Q[:, :-1])
        T_mid = 0.5 * (T_hat[:, 1:] + T_hat[:, :-1])
        total_heat_in = Q_mid.sum(dim=1) * dt
        delta_T_change = T_hat[:, -1] - T_hat[:, 0]  # ΔT_final − ΔT_initial
        stored_energy = self.rho_Cp * delta_T_change

        convected_energy = (self.h_conv * T_mid * self.A_over_V).sum(dim=1) * dt

        residual = total_heat_in - stored_energy - convected_energy
        if return_residual:
            return residual
        return residual.pow(2).mean()

    # -------------------------------------------------------- 5. Smoothness regularisation
    def smoothness_loss(
        self,
        T_hat: torch.Tensor,
        epsilon_hat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Penalise second-order finite differences (roughness).
        Prevents unphysical high-frequency oscillations.
        """
        d2T = T_hat[:, 2:] - 2 * T_hat[:, 1:-1] + T_hat[:, :-2]
        d2eps = epsilon_hat[:, 2:] - 2 * epsilon_hat[:, 1:-1] + epsilon_hat[:, :-2]
        return (d2T.pow(2).mean() + d2eps.pow(2).mean()) / 2.0

    # -------------------------------------------------------- 6. SOC non-negativity (PINN)
    def soc_feasibility_loss(
        self,
        soc_hat: Optional[torch.Tensor] = None,
        T_hat: Optional[torch.Tensor] = None,
        epsilon_hat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        PINN soft penalty: SOC non-negativity + ΔT proxy + strain feasibility.

            L_soc = ReLU(−SOC)² + ReLU(SOC−1)²  (if soc_hat given)
            + ReLU(−ΔT−50)² + ReLU(ΔT−200)²    (T proxy when no SOC)
            + ReLU(|ε| − 0.1)²                  (if epsilon_hat given; strain sanity)
        """
        dev = (
            T_hat.device if T_hat is not None
            else (epsilon_hat.device if epsilon_hat is not None
                  else (soc_hat.device if soc_hat is not None else torch.device("cpu")))
        )
        loss = torch.zeros((), device=dev)

        if soc_hat is not None:
            neg_violation = F.relu(-soc_hat).pow(2).mean()
            over_violation = F.relu(soc_hat - 1.0).pow(2).mean()
            loss = loss + neg_violation + over_violation

        if T_hat is not None:
            T_neg_violation = F.relu(-T_hat - 50.0).pow(2).mean()
            T_max_violation = F.relu(T_hat - 200.0).pow(2).mean()
            loss = loss + T_neg_violation + T_max_violation

        if epsilon_hat is not None:
            # Strain sanity: |ε| < 0.1 (data_sanity_check uses similar bound)
            eps_violation = F.relu(epsilon_hat.abs() - 0.1).pow(2).mean()
            loss = loss + eps_violation

        return loss

    # -------------------------------------------------------- 7. Yield strain limit (PINN)
    def yield_strain_loss(
        self,
        epsilon_hat: torch.Tensor,
    ) -> torch.Tensor:
        """
        PINN soft penalty: predicted strain must not exceed yield limit.

            L_yield = λ₂ · ReLU(|ε̂| − ε_yield)²

        This prevents the model from predicting unphysical strains that
        would imply plastic deformation or material failure.
        """
        violation = F.relu(epsilon_hat.abs() - self.epsilon_yield)
        return violation.pow(2).mean()

    # -------------------------------------------------------- 8. Thermal-strain coupling
    def thermal_strain_consistency_loss(
        self,
        T_hat: torch.Tensor,
        epsilon_hat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Soft constraint: thermal contribution to strain consistency.
            ε_thermal_component ≈ α_CTE · T̂
        """
        eps_thermal_expected = self.alpha_CTE * T_hat
        residual = epsilon_hat - eps_thermal_expected
        return residual.pow(2).mean() * 0.01

    # -------------------------------------------------------- combined
    def compute_all(
        self,
        delta_lambda: torch.Tensor,
        T_hat: torch.Tensor,
        epsilon_hat: torch.Tensor,
        Q: Optional[torch.Tensor] = None,
        T_true: Optional[torch.Tensor] = None,
        epsilon_true: Optional[torch.Tensor] = None,
        soc_hat: Optional[torch.Tensor] = None,
        weights: Optional[Dict[str, float]] = None,
        norm_stats: Optional[Dict[str, tuple]] = None,
        use_gt_epsilon_for_fbg: bool = False,
        use_gt_T_for_fbg: bool = False,
        tf_alpha: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all loss components and weighted total.

        tf_alpha (0..1): blend factor for teacher-forcing.
          0 = use model prediction only, 1 = use ground-truth only.
          Values in between create a linear blend for smooth transition.

        When norm_stats is provided, physics losses (FBG, PDE, energy, rate,
        yield_strain, soc_feasibility) use de-normalized physical values so
        the loss reflects actual physical residuals.

        T_phys must be ΔT (relative to ambient). Use temperature_representation
        ("deltaT" | "absoluteT") from config; if "absoluteT", convert
        T_phys = T_phys - T_ambient.

        Parameters
        ----------
        weights : dict mapping loss name → weight.
        norm_stats : dict with keys delta_lambda, T_true, epsilon_true, Q.
            Each value is (mean, std) for de-normalization: x_phys = x_norm * std + mean.
        """
        assert T_hat.dim() == 3 and T_hat.size(-1) == 1, "T_hat must be (B,L,1)"
        assert delta_lambda.dim() == 3 and delta_lambda.size(-1) == 1, "delta_lambda must be (B,L,1)"
        assert Q is None or (Q.dim() == 3 and Q.size(-1) == 1), "Q must be None or (B,L,1)"
        if weights is None:
            weights = {
                "data": 1.0,
                "fbg": 0.1,
                "pde": 0.1,
                "rate": 0.01,
                "energy": 0.1,
                "smooth": 0.001,
                "soc_feasibility": 0.1,
                "yield_strain": 0.1,
            }

        losses: Dict[str, torch.Tensor] = {}

        # Data reconstruction (normalized MSE for NN training)
        zero_scalar = torch.tensor(0.0, device=T_hat.device)
        if T_true is not None and epsilon_true is not None:
            losses["data_T"] = (T_hat - T_true).pow(2).mean()
            losses["data_eps"] = (epsilon_hat - epsilon_true).pow(2).mean()
            losses["data"] = losses["data_T"] + losses["data_eps"]
        else:
            losses["data_T"] = zero_scalar
            losses["data_eps"] = zero_scalar
            losses["data"] = zero_scalar

        # De-normalize for physics losses when norm_stats available
        if norm_stats is not None:
            mean_dl, std_dl = norm_stats.get("delta_lambda", (0.0, 1.0))
            mean_T, std_T = norm_stats.get("T_true", (0.0, 1.0))
            mean_eps, std_eps = norm_stats.get("epsilon_true", (0.0, 1.0))
            mean_Q, std_Q = norm_stats.get("Q", (0.0, 1.0))

            dl_phys = delta_lambda * std_dl + mean_dl
            T_phys = T_hat * std_T + mean_T
            # Config-driven: never infer from mean_T; use explicit temperature_representation
            if self.temperature_representation == "absolute":
                T_phys = T_phys - self.T_ambient
            eps_phys = epsilon_hat * std_eps + mean_eps
            Q_phys = Q * std_Q + mean_Q if Q is not None else None
        else:
            dl_phys = delta_lambda
            T_phys = T_hat
            eps_phys = epsilon_hat
            Q_phys = Q

        # FBG teacher forcing with gradual blend (tf_alpha: 1=full GT, 0=full model)
        alpha = max(0.0, min(1.0, tf_alpha))
        if norm_stats is not None:
            if use_gt_T_for_fbg and T_true is not None and alpha > 0:
                T_gt_phys = T_true * std_T + mean_T
                if self.temperature_representation == "absolute":
                    T_gt_phys = T_gt_phys - self.T_ambient
                T_fbg = alpha * T_gt_phys + (1.0 - alpha) * T_phys
            else:
                T_fbg = T_phys
            if use_gt_epsilon_for_fbg and epsilon_true is not None and alpha > 0:
                eps_gt_phys = epsilon_true * std_eps + mean_eps
                eps_fbg = alpha * eps_gt_phys + (1.0 - alpha) * eps_phys
            else:
                eps_fbg = eps_phys
        else:
            if use_gt_T_for_fbg and T_true is not None and alpha > 0:
                T_fbg = alpha * T_true + (1.0 - alpha) * T_phys
            else:
                T_fbg = T_phys
            if use_gt_epsilon_for_fbg and epsilon_true is not None and alpha > 0:
                eps_fbg = alpha * epsilon_true + (1.0 - alpha) * eps_phys
            else:
                eps_fbg = eps_phys
        # use_huber=True: Huber(whitened, delta=1) caps outlier spikes (100pm→50σ → no gradient explosion)
        losses["fbg_chi2_mean"] = self.fbg_consistency_loss(dl_phys, T_fbg, eps_fbg, use_huber=True)
        losses["rate"] = self.strain_rate_loss(eps_phys)
        losses["smooth"] = self.smoothness_loss(T_phys, eps_phys)

        # PINN feasibility (physical T and ε)
        losses["soc_feasibility"] = self.soc_feasibility_loss(
            soc_hat=soc_hat, T_hat=T_phys, epsilon_hat=eps_phys,
        )
        losses["yield_strain"] = self.yield_strain_loss(eps_phys)

        if Q_phys is not None:
            pde_residual = self.heat_pde_loss(T_phys, Q_phys, return_residual=True)
            energy_residual = self.energy_conservation_loss(T_phys, Q_phys, return_residual=True)

            def _abs_mean_per_sample(x: torch.Tensor) -> torch.Tensor:
                """x: (B, ...) -> (B,) per-sample abs mean (robust to shape changes)."""
                return x.abs().flatten(1).mean(dim=1)

            eps = 1e-6
            dt_t = torch.as_tensor(self.dt, device=T_phys.device, dtype=T_phys.dtype)
            # PDE scale: r = ρCp·dT/dt − Q + cooling; scale by sum of term magnitudes (not just Q)
            dT_dt = (T_phys[:, 1:] - T_phys[:, :-1]) / dt_t
            Q_mid = 0.5 * (Q_phys[:, 1:] + Q_phys[:, :-1])
            T_mid = 0.5 * (T_phys[:, 1:] + T_phys[:, :-1])
            cooling = self.h_conv * T_mid * self.A_over_V
            rhoCp_dT = self.rho_Cp * dT_dt
            scale_pde_per_sample = (
                _abs_mean_per_sample(rhoCp_dT)
                + _abs_mean_per_sample(Q_mid)
                + _abs_mean_per_sample(cooling)
                + eps
            ).detach()
            # Energy scale: sum(|Q|)*dt (not |sum(Q)*dt|) to avoid near-zero when Q oscillates
            E_scale_per_sample = (Q_phys.abs().sum(dim=1).squeeze(-1) * dt_t).clamp(min=eps).detach()

            # Per-sample normalized PDE loss + Huber
            pde_scaled = pde_residual / scale_pde_per_sample.unsqueeze(1).unsqueeze(2)
            pde_huber = F.huber_loss(pde_scaled, torch.zeros_like(pde_scaled), delta=1.0, reduction="none")
            pde_per_sample = pde_huber.mean(dim=(1, 2))
            losses["pde_raw"] = pde_residual.pow(2).mean()
            losses["pde"] = pde_per_sample.mean()

            # Per-sample normalized Energy loss + Huber
            energy_scaled = energy_residual / E_scale_per_sample
            energy_huber = F.huber_loss(energy_scaled, torch.zeros_like(energy_scaled), delta=1.0, reduction="mean")
            losses["energy_raw"] = energy_residual.pow(2).mean()
            losses["energy"] = energy_huber

            # Diagnostics (for train vs val comparison); use abs_mean to avoid sign cancellation
            losses["_pde_residual_abs_mean"] = pde_residual.abs().mean()
            losses["_energy_residual_abs_mean"] = energy_residual.abs().mean()
            losses["_Q_scale_mean"] = scale_pde_per_sample.mean()
            losses["_E_scale_mean"] = E_scale_per_sample.mean()
        else:
            losses["pde"] = torch.tensor(0.0, device=T_hat.device)
            losses["energy"] = torch.tensor(0.0, device=T_hat.device)

        # Explicit *_weighted and total = sum(weighted) (no loop, no double-count)
        # Data weights (allow per-output control for stage-wise training)
        w_data_T = float(weights.get("data_T", weights.get("data", 1.0)))
        w_data_eps = float(weights.get("data_eps", weights.get("data", 1.0)))
        zero_T = torch.tensor(0.0, device=T_hat.device)
        losses["data_weighted"] = (
            w_data_T * losses.get("data_T", zero_T)
            + w_data_eps * losses.get("data_eps", zero_T)
        )
        w_fbg = float(weights.get("fbg", 0.1))
        w_pde = float(weights.get("pde", 0.1))
        w_energy = float(weights.get("energy", 0.1))
        w_rate = float(weights.get("rate", 0.01))
        w_smooth = float(weights.get("smooth", 0.001))
        w_soc = float(weights.get("soc_feasibility", 0.1))
        w_yield = float(weights.get("yield_strain", 0.1))

        losses["fbg_raw"] = losses["fbg_chi2_mean"]
        losses["fbg_weighted"] = w_fbg * losses["fbg_chi2_mean"]
        losses["pde_weighted"] = w_pde * losses["pde"]
        losses["energy_weighted"] = w_energy * losses["energy"]
        losses["rate_weighted"] = w_rate * losses["rate"]
        losses["smooth_weighted"] = w_smooth * losses["smooth"]
        losses["soc_feasibility_weighted"] = w_soc * losses["soc_feasibility"]
        losses["yield_strain_weighted"] = w_yield * losses["yield_strain"]

        losses["total"] = (
            losses["data_weighted"]
            + losses["fbg_weighted"]
            + losses["pde_weighted"]
            + losses["energy_weighted"]
            + losses["rate_weighted"]
            + losses["smooth_weighted"]
            + losses["soc_feasibility_weighted"]
            + losses["yield_strain_weighted"]
        )
        # Dashboard consistency: "data" always equals data_weighted (stage 1/2 use single-head)
        losses["data"] = losses["data_weighted"]

        return losses


if __name__ == "__main__":
    B, L = 4, 128
    phy = PhysicsLoss()

    dl = torch.randn(B, L, 1) * 1e-10
    T_hat = torch.randn(B, L, 1) * 5.0
    eps_hat = torch.randn(B, L, 1) * 1e-4
    Q = torch.rand(B, L, 1) * 1e6
    T_true = T_hat + torch.randn_like(T_hat) * 0.1
    eps_true = eps_hat + torch.randn_like(eps_hat) * 1e-6

    losses = phy.compute_all(dl, T_hat, eps_hat, Q, T_true, eps_true)
    for k, v in losses.items():
        print(f"  {k:20s}: {v.item():.6e}")

    # Test PINN constraints
    eps_over_yield = torch.ones(B, L, 1) * 0.05  # above yield
    yield_loss = phy.yield_strain_loss(eps_over_yield)
    print(f"\n  yield (over limit): {yield_loss.item():.6e}")

    soc_negative = torch.tensor([-0.1])
    soc_loss = phy.soc_feasibility_loss(soc_hat=soc_negative.unsqueeze(0).unsqueeze(0))
    print(f"  soc (negative):     {soc_loss.item():.6e}")

    print("PhysicsLoss OK")
