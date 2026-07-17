"""
FBG-PhysNet integrated model (class name: DynOpticRWKV).

I assembled this top-level network from:
    1. FBG optical coupling — Bragg constraint manifold
    2. Multi-scale Fourier embedding
    3. Dual-branch RWKV-7 (thermal + strain)
    4. Cross-Gating between branches
    5. Q-FiLM electrochemical heat conditioning
    6. Nine-term physics loss (ECTM hierarchy)
    7. Inverse decoupler helpers and battery heat source

The PyTorch class remains DynOpticRWKV for checkpoint compatibility with our
trained stage3_q_best.pt weights (~10.9 M parameters, d_model=256).
"""

import torch
import torch.nn as nn
import yaml
from pathlib import Path
from typing import Dict, Optional, Tuple

from .dual_branch_rwkv import DualBranchRWKV
from .fbg_optical_model import FBGOpticalModel
from .physics_loss import PhysicsLoss
from .inverse_decoupler import InverseDecoupler
from .pinn_battery_source import BatteryHeatSource


class DynOpticRWKV(nn.Module):
    """
    FBG-PhysNet integrated network (checkpoint-compatible class name DynOpticRWKV).

    Decouples internal temperature T(t) and strain ε(t) from a single
    FBG wavelength shift signal Δλ(t) under dynamic driving conditions.

    Parameters
    ----------
    d_model : int
        RWKV hidden dimension.
    thermal_layers : int
        Number of RWKV blocks in thermal branch.
    strain_layers : int
        Number of RWKV blocks in strain branch.
    d_ff : int
        Channel-mix feed-forward width.
    cross_gate_layers : int
        Number of cross-gating refinement layers.
    head_hidden : int
        MLP head hidden dimension.
    fourier_freqs : int
        Number of Fourier frequencies per scale.
    dropout : float
        Dropout rate.
    fbg_params : dict
        FBG optical model parameters.
    battery_params : dict
        Battery heat source parameters.
    loss_weights : dict
        Physics loss term weights.
    dt : float
        Sampling time step [s].
    """

    def __init__(
        self,
        d_model: int = 128,
        thermal_layers: int = 3,
        strain_layers: int = 3,
        d_ff: int = 512,
        cross_gate_layers: int = 2,
        head_hidden: int = 64,
        fourier_freqs: int = 64,
        enable_temporal_fusion: bool = True,
        temporal_kernel_sizes: Tuple[int, ...] = (3, 7, 15),
        dropout: float = 0.0,
        fbg_params: Optional[dict] = None,
        battery_params: Optional[dict] = None,
        loss_weights: Optional[Dict[str, float]] = None,
        physics_params: Optional[dict] = None,
        dt: float = 0.001,
        enable_residual_learning: bool = True,
        residual_lp_kernel: int = 9,
        enable_uncertainty_weighting: bool = False,
        enable_hard_mining: bool = False,
        hard_mining_alpha: float = 0.35,
        enable_temperature_bias_calibration: bool = True,
        max_temperature_bias_k: float = 5.0,
        use_rwkv7: bool = False,        # ← RWKV-7 "Goose" matrix-state backbone
        rwkv7_num_heads: int = 4,
    ):
        super().__init__()

        # Core AI network (v6 vector-state or v7 matrix-state backbone)
        self.backbone = DualBranchRWKV(
            d_input=1,
            d_model=d_model,
            thermal_layers=thermal_layers,
            strain_layers=strain_layers,
            d_ff=d_ff,
            cross_gate_layers=cross_gate_layers,
            head_hidden=head_hidden,
            fourier_freqs=fourier_freqs,
            enable_temporal_fusion=enable_temporal_fusion,
            temporal_kernel_sizes=temporal_kernel_sizes,
            dropout=dropout,
            use_rwkv7=use_rwkv7,
            rwkv7_num_heads=rwkv7_num_heads,
        )

        # Physics modules
        fbg_p = fbg_params or {}
        self.fbg = FBGOpticalModel(**fbg_p)

        batt_p = battery_params or {}
        self.battery = BatteryHeatSource(**batt_p)

        # Loss and inverse problem (physics params from config when physics_params provided)
        loss_p = {
            "K_epsilon": self.fbg.K_epsilon.item(),
            "K_T": self.fbg.K_T.item(),
            "lambda_B": self.fbg.lambda_B.item(),
            "noise_std": fbg_p.get("noise_std", 1e-12),
            "dt": dt,
        }
        if physics_params:
            loss_p.update(physics_params)
        self.physics_loss = PhysicsLoss(**loss_p)
        assert abs(self.physics_loss.dt - dt) < 1e-12, (
            f"dt mismatch: physics_loss.dt={self.physics_loss.dt}, expected={dt}"
        )

        self.inverse = InverseDecoupler(
            K_epsilon=self.fbg.K_epsilon.item(),
            K_T=self.fbg.K_T.item(),
            lambda_B=self.fbg.lambda_B.item(),
        )

        self.loss_weights = loss_weights or {
            "data": 1.0,
            "fbg": 0.1,
            "pde": 0.1,
            "rate": 0.01,
            "energy": 0.1,
            "smooth": 0.001,
            "tikhonov": 0.0001,
            "soc_feasibility": 0.1,
            "yield_strain": 0.1,
            "bias_reg": 1.0e-4,
        }

        # Normalization stats for physical-scale physics loss (Option A)
        self.norm_stats: Optional[Dict[str, tuple]] = None
        # Config-driven weights and teacher forcing (set from train.py per stage/epoch)
        self._stage_weights_override: Optional[Dict[str, float]] = None
        self._teacher_forcing: Optional[tuple] = None  # (use_gt_epsilon_for_fbg, use_gt_T_for_fbg)
        self._tf_alpha: float = 0.0  # blend factor: 1=full GT, 0=full model
        self.enable_residual_learning = bool(enable_residual_learning)
        self.residual_lp_kernel = int(residual_lp_kernel)
        if self.residual_lp_kernel < 3:
            self.residual_lp_kernel = 3
        if self.residual_lp_kernel % 2 == 0:
            self.residual_lp_kernel += 1

        self.enable_uncertainty_weighting = bool(enable_uncertainty_weighting)
        if self.enable_uncertainty_weighting:
            self.log_sigma_data = nn.Parameter(torch.tensor(0.0))
            self.log_sigma_fbg = nn.Parameter(torch.tensor(0.0))

        self.enable_hard_mining = bool(enable_hard_mining)
        self.hard_mining_alpha = float(max(0.0, min(1.0, hard_mining_alpha)))
        self.enable_temperature_bias_calibration = bool(enable_temperature_bias_calibration)
        self.max_temperature_bias_k = float(max(0.1, max_temperature_bias_k))
        if self.enable_temperature_bias_calibration:
            # Learnable ambient/reference offset, bounded in Kelvin.
            self.temperature_bias_raw = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_buffer("temperature_bias_raw", torch.tensor(0.0), persistent=False)

    def set_norm_stats(self, stats: Dict[str, tuple]):
        """Set dataset normalization stats for physical-unit physics loss."""
        self.norm_stats = {k: tuple(float(x) for x in v) for k, v in stats.items()}

    def set_stage_weights(self, weights: Optional[Dict[str, float]]):
        """Set config-driven weights for compute_all (overrides _stage_weights)."""
        self._stage_weights_override = weights

    def set_teacher_forcing(self, use_gt_epsilon_for_fbg: bool, use_gt_T_for_fbg: bool, alpha: float = 1.0):
        """Set FBG teacher forcing flags and blend alpha for compute_all.
        alpha: 1.0 = full GT (classic teacher forcing), 0.0 = full model prediction."""
        self._teacher_forcing = (use_gt_epsilon_for_fbg, use_gt_T_for_fbg)
        self._tf_alpha = max(0.0, min(1.0, alpha))

    def _physics_baseline(self, delta_lambda: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Physics-inspired baseline from Δλ decomposition:
          - slow component -> thermal baseline via K_T
          - fast component -> strain baseline via K_epsilon
        """
        # Baseline must be computed in physical units and then mapped back to
        # normalized target space. Using normalized delta_lambda directly here
        # causes catastrophic scale explosion.
        if self.norm_stats is None:
            z = torch.zeros_like(delta_lambda)
            return z, z

        mean_dl, std_dl = self.norm_stats.get("delta_lambda", (0.0, 1.0))
        mean_T, std_T = self.norm_stats.get("T_true", (0.0, 1.0))
        mean_eps, std_eps = self.norm_stats.get("epsilon_true", (0.0, 1.0))
        std_T = max(float(std_T), 1e-8)
        std_eps = max(float(std_eps), 1e-12)

        dl_phys = delta_lambda * std_dl + mean_dl
        rel = dl_phys / self.fbg.lambda_B.to(delta_lambda.device)
        x = rel.transpose(1, 2)  # (B,1,L)
        k = self.residual_lp_kernel
        slow = torch.nn.functional.avg_pool1d(x, kernel_size=k, stride=1, padding=k // 2)
        slow = slow.transpose(1, 2)  # (B,L,1)
        fast = rel - slow

        k_t = torch.clamp(self.fbg.K_T.to(delta_lambda.device), min=1e-8)
        k_eps = torch.clamp(self.fbg.K_epsilon.to(delta_lambda.device), min=1e-8)
        T_base_phys = slow / k_t
        eps_base_phys = fast / k_eps

        # De-bias: slow/K_T includes strain contamination (K_ε/K_T·ε_slow ≈ +19K).
        # Remove per-window mean so baseline keeps shape but not offset.
        T_base_phys = T_base_phys - T_base_phys.mean(dim=1, keepdim=True)
        eps_base_phys = eps_base_phys - eps_base_phys.mean(dim=1, keepdim=True)

        # Convert physical baseline back to normalized supervision space.
        # After de-meaning, these are zero-mean fluctuations in physical units.
        T_base = T_base_phys / std_T
        eps_base = eps_base_phys / std_eps

        T_base = T_base.clamp(min=-5.0, max=5.0)
        eps_base = eps_base.clamp(min=-5.0, max=5.0)
        return T_base, eps_base

    def _compose_predictions(self, delta_lambda: torch.Tensor, out: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if not self.enable_residual_learning:
            return out

        T_base, eps_base = self._physics_baseline(delta_lambda)
        T_res = out["T_hat"]
        eps_res = out["epsilon_hat"]
        out["T_base"] = T_base
        out["epsilon_base"] = eps_base
        out["T_residual"] = T_res
        out["epsilon_residual"] = eps_res
        out["T_hat"] = T_base + T_res
        out["epsilon_hat"] = eps_base + eps_res
        return out

    def _temperature_bias_terms(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Temperature bias calibration in physically interpretable units.
        Returns normalized-space bias (for prediction) and Kelvin bias (for regularization/logging).
        """
        if not self.enable_temperature_bias_calibration:
            z = torch.zeros((), device=device)
            return z, z
        if self.norm_stats is None or "T_true" not in self.norm_stats:
            z = torch.zeros((), device=device)
            return z, z

        _, std_T = self.norm_stats["T_true"]
        std_T = max(float(std_T), 1e-8)
        bias_k = self.max_temperature_bias_k * torch.tanh(self.temperature_bias_raw.to(device))
        bias_z = bias_k / std_T
        return bias_z, bias_k

    # ------------------------------------------------------------ inference
    def forward(
        self, delta_lambda: torch.Tensor, q: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Inference: Δλ(t) → T̂(t), ε̂(t).

        Parameters
        ----------
        delta_lambda : (B, L, 1)
            Raw FBG wavelength shift signal.

        Returns
        -------
        dict with 'T_hat', 'epsilon_hat', 'h_T', 'h_eps'.
        """
        out = self.backbone(delta_lambda, q)  # Q-FiLM conditioning
        out = self._compose_predictions(delta_lambda, out)
        bias_z, bias_k = self._temperature_bias_terms(delta_lambda.device)
        out["T_bias_z"] = bias_z
        out["T_bias_k"] = bias_k
        out["T_hat"] = out["T_hat"] + bias_z
        return out

    # -------------------------------------------------------- training step
    def training_step(
        self,
        delta_lambda: torch.Tensor,
        T_true: Optional[torch.Tensor] = None,
        epsilon_true: Optional[torch.Tensor] = None,
        Q: Optional[torch.Tensor] = None,
        I_current: Optional[torch.Tensor] = None,
        stage: int = 3,
    ) -> Dict[str, torch.Tensor]:
        """
        Full training step with all physics losses.

        Parameters
        ----------
        delta_lambda : (B, L, 1)
        T_true       : (B, L, 1)  Ground truth temperature [optional]
        epsilon_true : (B, L, 1)  Ground truth strain [optional]
        Q            : (B, L, 1)  Heat source [optional, computed from I if absent]
        I_current    : (B, L, 1)  Current profile [optional, for Q computation]
        stage        : int
            Training stage (1=thermal, 2=strain, 3=joint).
        """
        out = self.backbone(delta_lambda, Q)  # Q-FiLM conditioning
        out = self._compose_predictions(delta_lambda, out)
        T_hat = out["T_hat"]
        eps_hat = out["epsilon_hat"]
        bias_z, bias_k = self._temperature_bias_terms(delta_lambda.device)
        out["T_bias_z"] = bias_z
        out["T_bias_k"] = bias_k
        T_hat = T_hat + bias_z

        # Compute Q from current if needed and not provided
        # Q needs absolute temperature [K]; branch by temperature_representation to avoid double-add T_ambient
        if Q is None and I_current is not None:
            if self.norm_stats and "T_true" in self.norm_stats:
                mean_T, std_T = self.norm_stats["T_true"]
                T_hat_denorm = T_hat.detach() * std_T + mean_T
            else:
                T_hat_denorm = T_hat.detach()
            if self.physics_loss.temperature_representation == "absolute":
                T_for_Q = T_hat_denorm  # already absolute K
            else:
                T_for_Q = T_hat_denorm + self.physics_loss.T_ambient  # ΔT -> absolute K
            Q = self.battery.volumetric_heat(I_current, T_for_Q)

        # Physics losses in physical units when norm_stats set (Option A)
        # FBG teacher forcing: from config (set via set_teacher_forcing) or stage default
        use_gt_eps = self._teacher_forcing[0] if self._teacher_forcing is not None else (stage == 1)
        use_gt_T = self._teacher_forcing[1] if self._teacher_forcing is not None else (stage == 2)
        weights = self._stage_weights_override if self._stage_weights_override is not None else self._stage_weights(stage)
        losses = self.physics_loss.compute_all(
            delta_lambda, T_hat, eps_hat, Q, T_true, epsilon_true,
            soc_hat=None,
            weights=weights,
            norm_stats=self.norm_stats,
            use_gt_epsilon_for_fbg=use_gt_eps,
            use_gt_T_for_fbg=use_gt_T,
            tf_alpha=self._tf_alpha,
        )

        # Tikhonov regularisation in physical domain (Option A consistency)
        if self.norm_stats and "T_true" in self.norm_stats and "epsilon_true" in self.norm_stats:
            mean_T, std_T = self.norm_stats["T_true"]
            mean_eps, std_eps = self.norm_stats["epsilon_true"]
            T_tik = T_hat * std_T + mean_T
            eps_tik = eps_hat * std_eps + mean_eps
        else:
            T_tik, eps_tik = T_hat, eps_hat
        losses["tikhonov"] = self.inverse.tikhonov_regularisation(T_tik, eps_tik)
        tik_w = float(weights.get("tikhonov", self.loss_weights.get("tikhonov", 0.0)))
        losses["tikhonov_weighted"] = tik_w * losses["tikhonov"]
        losses["total"] = losses["total"] + losses["tikhonov_weighted"]
        bias_reg = (bias_k / self.max_temperature_bias_k).pow(2)
        bias_reg_w = float(weights.get("bias_reg", self.loss_weights.get("bias_reg", 0.0)))
        losses["bias_reg"] = bias_reg
        losses["bias_reg_weighted"] = bias_reg_w * bias_reg
        losses["total"] = losses["total"] + losses["bias_reg_weighted"]

        # Preserve raw objective before aggressive weighting tricks.
        losses["raw_total_loss"] = losses["total"]

        # Hard example mining: upweight hard time slices for supervised fitting.
        if self.enable_hard_mining and T_true is not None and epsilon_true is not None:
            err_t = (T_hat - T_true).pow(2)
            err_e = (eps_hat - epsilon_true).pow(2)
            err = (err_t + err_e).detach()
            denom = err.mean().clamp(min=1e-8)
            hard_w = (err / denom).clamp(min=1.0, max=6.0)
            hard_mse = ((err_t + err_e) * hard_w).mean()
            base_mse = (err_t + err_e).mean().clamp(min=1e-8)
            data_scale = losses["data_weighted"] / base_mse
            hard_data_weighted = hard_mse * data_scale
            losses["hard_data_weighted"] = hard_data_weighted
            losses["total"] = losses["total"] - losses["data_weighted"] + (
                (1.0 - self.hard_mining_alpha) * losses["data_weighted"]
                + self.hard_mining_alpha * hard_data_weighted
            )
        else:
            losses["hard_data_weighted"] = losses["data_weighted"]

        # Uncertainty-adaptive balancing for supervised vs FBG terms.
        if self.enable_uncertainty_weighting:
            s_data = torch.clamp(self.log_sigma_data, min=-4.0, max=4.0)
            s_fbg = torch.clamp(self.log_sigma_fbg, min=-4.0, max=4.0)
            data_term = losses["hard_data_weighted"]
            fbg_term = losses["fbg_weighted"]
            rest = losses["total"] - data_term - fbg_term
            adaptive_raw = torch.exp(-s_data) * data_term + s_data + torch.exp(-s_fbg) * fbg_term + s_fbg
            # Enforce non-negative adaptive term to keep every logged loss component physical/intuitive.
            adaptive = torch.clamp(adaptive_raw, min=0.0)
            losses["adaptive_balance_loss"] = adaptive
            losses["total"] = rest + adaptive
        else:
            losses["adaptive_balance_loss"] = torch.tensor(0.0, device=losses["total"].device)

        # Safety clamp: keep logged/trained objective non-negative for stable monitoring semantics.
        losses["total"] = torch.clamp(losses["total"], min=0.0)

        # Normalized fit index (dimensionless, easier to compare across runs).
        losses["normalized_fit_loss"] = (
            losses.get("data_T", torch.tensor(0.0, device=losses["total"].device))
            + losses.get("data_eps", torch.tensor(0.0, device=losses["total"].device))
            + losses.get("fbg_chi2_mean", torch.tensor(0.0, device=losses["total"].device))
        ) / 3.0

        losses.update(out)
        required = ["total", "data_weighted", "fbg_weighted", "pde_weighted", "energy_weighted"]
        for k in required:
            assert k in losses, f"Missing loss key: {k}"
        return losses

    def _stage_weights(self, stage: int) -> Dict[str, float]:
        """
        Fallback stage weights (only used when train.py does NOT call set_stage_weights()).
        Keep this aligned with config.yaml to prevent silent mismatch.
        """
        w = dict(self.loss_weights)
        for k, v in list(w.items()):
            if isinstance(v, str):
                w[k] = float(v)

        w.setdefault("data_T", w.get("data", 1.0))
        w.setdefault("data_eps", w.get("data", 1.0))

        if stage == 1:
            w["data_T"] = 1.0
            w["data_eps"] = 0.0
            w["fbg"] = 0.01
            w["pde"] = 0.05
            w["energy"] = 0.02
            w["rate"] = 0.0
            w["yield_strain"] = 0.0
            w["soc_feasibility"] = 0.0
            w["smooth"] = w.get("smooth", 0.001)
            w["bias_reg"] = w.get("bias_reg", 1.0e-4)
        elif stage == 2:
            w["data_T"] = 0.0
            w["data_eps"] = 1.0
            w["fbg"] = 0.05
            w["pde"] = 0.0
            w["energy"] = 0.0
            w["rate"] = 0.01
            w["yield_strain"] = 0.1
            w["soc_feasibility"] = 0.0
            w["smooth"] = w.get("smooth", 0.001)
            w["bias_reg"] = w.get("bias_reg", 5.0e-5)
        else:
            w["data_T"] = 1.0
            w["data_eps"] = 1.0
            w["fbg"] = 0.1
            w["pde"] = 0.05
            w["energy"] = 0.05
            w["rate"] = 0.01
            w["yield_strain"] = 0.1
            w["soc_feasibility"] = 0.1
            w["smooth"] = w.get("smooth", 0.001)
            w["bias_reg"] = w.get("bias_reg", 5.0e-5)

        return w

    # -------------------------------------------------------- freeze helpers
    def set_stage(self, stage: int):
        """Configure network freezing for the given training stage."""
        self.backbone.unfreeze_all()
        if stage == 1:
            self.backbone.freeze_strain()
        elif stage == 2:
            self.backbone.freeze_thermal()

    # -------------------------------------------------------- config loading
    @classmethod
    def from_config(cls, config_path: str) -> "DynOpticRWKV":
        """Build model from config.yaml."""
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        model_cfg = cfg.get("model", {})
        fbg_cfg = cfg.get("fbg", {})
        loss_cfg = cfg.get("loss", {})
        batt_cfg = cfg.get("battery", {})

        rwkv = model_cfg.get("rwkv", {})
        db = model_cfg.get("dual_branch", {})
        fe = model_cfg.get("fourier_embedding", {})
        tf = model_cfg.get("temporal_fusion", {})
        aggr = model_cfg.get("aggressive_upgrade", {})
        calib = model_cfg.get("calibration", {})

        def _f(x, default):
            v = loss_cfg.get(x, default)
            return float(v) if v is not None else float(default)

        loss_weights = {
            "data": _f("lambda_data", 1.0),
            "fbg": _f("lambda_fbg_consistency", 0.1),
            "pde": _f("lambda_pde_thermal", 0.1),
            "rate": _f("lambda_strain_rate_bound", 0.01),
            "energy": _f("lambda_energy_conservation", 0.1),
            "smooth": 0.001,
            "tikhonov": _f("lambda_tikhonov", 0.0001),
            "soc_feasibility": _f("lambda_soc_feasibility", 0.1),
            "yield_strain": _f("lambda_yield_strain", 0.1),
            "bias_reg": _f("lambda_temperature_bias_reg", 1.0e-4),
        }

        fbg_params = {
            "lambda_B": fbg_cfg.get("lambda_B", 1550e-9),
            "p_e": fbg_cfg.get("p_e", 0.22),
            "alpha_f": fbg_cfg.get("alpha_f", 0.55e-6),
            "xi": fbg_cfg.get("xi", 6.67e-6),
            "noise_std": fbg_cfg.get("noise_std", 1e-12),
        }
        if "K_epsilon" in fbg_cfg:
            fbg_params["K_epsilon"] = fbg_cfg["K_epsilon"]
        if "K_T" in fbg_cfg:
            fbg_params["K_T"] = fbg_cfg["K_T"]

        battery_params = {
            "Q_cap": batt_cfg.get("capacity", 50.0),
            "R0": batt_cfg.get("internal_resistance", 0.02),
            "volume": batt_cfg.get("thickness", 0.01) * batt_cfg.get("width", 0.1) * batt_cfg.get("height", 0.2),
        }

        t, w, h = batt_cfg.get("thickness", 0.01), batt_cfg.get("width", 0.1), batt_cfg.get("height", 0.2)
        A_over_V = 2.0 * (1.0 / t + 1.0 / w + 1.0 / h)  # [m⁻¹] for lumped convection

        data_cfg = cfg.get("data", {})
        physics_params = {
            "rho_Cp": batt_cfg.get("rho", 2500.0) * batt_cfg.get("Cp", 1000.0),
            "h_conv": batt_cfg.get("h_conv", 10.0),
            "T_ambient": batt_cfg.get("T_ambient", 298.15),
            "alpha_CTE": batt_cfg.get("alpha_CTE", 10.0e-6),
            "k_thermal": batt_cfg.get("k_thermal", 1.0),
            "epsilon_dot_max": loss_cfg.get("epsilon_dot_max", 1.0e-3),
            "epsilon_yield": loss_cfg.get("epsilon_yield", 0.02),
            "A_over_V": A_over_V,
            "min_sigma_rel": float(fbg_cfg.get("min_sigma_rel", 1e-6)),
            "temperature_representation": data_cfg.get("temperature_representation", "deltaT"),
        }

        return cls(
            d_model=rwkv.get("d_model", 128),
            thermal_layers=db.get("thermal_layers", 3),
            strain_layers=db.get("strain_layers", 3),
            d_ff=rwkv.get("d_ff", 512),
            cross_gate_layers=db.get("cross_gate_layers", 2),
            head_hidden=db.get("head_hidden", 64),
            fourier_freqs=fe.get("num_frequencies", 64),
            enable_temporal_fusion=bool(tf.get("enabled", True)),
            temporal_kernel_sizes=tuple(int(k) for k in tf.get("kernel_sizes", [3, 7, 15])),
            dropout=rwkv.get("dropout", 0.0),
            use_rwkv7=bool(rwkv.get("use_rwkv7", False)),
            rwkv7_num_heads=int(rwkv.get("rwkv7_num_heads", 4)),
            fbg_params=fbg_params,
            battery_params=battery_params,
            loss_weights=loss_weights,
            physics_params=physics_params,
            dt=data_cfg.get("time_step", 0.001),
            enable_residual_learning=bool(aggr.get("enable_residual_learning", True)),
            residual_lp_kernel=int(aggr.get("residual_lp_kernel", 9)),
            enable_uncertainty_weighting=bool(aggr.get("enable_uncertainty_weighting", False)),
            enable_hard_mining=bool(aggr.get("enable_hard_mining", False)),
            hard_mining_alpha=float(aggr.get("hard_mining_alpha", 0.35)),
            enable_temperature_bias_calibration=bool(calib.get("enable_temperature_bias_calibration", True)),
            max_temperature_bias_k=float(calib.get("max_temperature_bias_k", 5.0)),
        )

    # -------------------------------------------------------- utilities
    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        backbone = self.backbone.count_parameters()
        return {
            "total": total,
            "backbone": backbone,
            "non_backbone": total - backbone,
        }

    def model_summary(self) -> str:
        pc = self.count_parameters()
        return (
            f"FBG-PhysNet Model Summary\n"
            f"{'=' * 40}\n"
            f"Total parameters:    {pc['total']:>10,}\n"
            f"Backbone parameters: {pc['backbone']:>10,}\n"
            f"Physics modules:     {pc['non_backbone']:>10,} (mostly buffers)\n"
            f"{'=' * 40}\n"
            f"{self.fbg.info()}\n"
            f"  {self.physics_loss.fbg_noise_info()}\n"
            f"{self.physics_loss.physics_params_info()}\n"
        )


if __name__ == "__main__":
    model = DynOpticRWKV(
        d_model=128, thermal_layers=3, strain_layers=3,
        d_ff=512, cross_gate_layers=2,
    )
    print(model.model_summary())

    B, L = 4, 128
    dl = torch.randn(B, L, 1) * 1e-10
    T_true = torch.randn(B, L, 1) * 5.0
    eps_true = torch.randn(B, L, 1) * 1e-4
    Q = torch.rand(B, L, 1) * 1e6
    I = torch.randn(B, L, 1) * 50.0

    # Inference
    out = model(dl)
    print(f"Inference: T̂ {out['T_hat'].shape}, ε̂ {out['epsilon_hat'].shape}")

    # Training step - Stage 1
    model.set_stage(1)
    losses1 = model.training_step(dl, T_true, epsilon_true=eps_true, Q=Q, stage=1)
    print(f"\nStage 1 losses:")
    for k, v in losses1.items():
        if isinstance(v, torch.Tensor) and v.dim() == 0:
            print(f"  {k}: {v.item():.6e}")

    # Training step - Stage 3
    model.set_stage(3)
    losses3 = model.training_step(dl, T_true, eps_true, Q=Q, I_current=I, stage=3)
    print(f"\nStage 3 losses:")
    for k, v in losses3.items():
        if isinstance(v, torch.Tensor) and v.dim() == 0:
            print(f"  {k}: {v.item():.6e}")

    # Config loading test
    config_path = Path(__file__).parent.parent / "config.yaml"
    if config_path.exists():
        model2 = DynOpticRWKV.from_config(str(config_path))
        print(f"\nFrom config: {model2.count_parameters()}")

    print("\nFBG-PhysNet (DynOpticRWKV) OK")
