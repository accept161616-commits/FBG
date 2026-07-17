"""
Inverse-problem helpers for FBG-PhysNet.

I provide utilities for weighting and uncertainty around the Bragg inverse.
"""

import torch
import torch.nn as nn
import math
from typing import Dict, Optional, Tuple


class InverseDecoupler(nn.Module):
    """
    Inverse problem base for FBG decoupling.

    The core challenge: the FBG equation
        Δλ/λ_B = K_ε · ε + K_T · T
    is a single equation in two unknowns (underdetermined).

    This class provides:
        1. Analytical sensitivity analysis
        2. Tikhonov regularisation
        3. Maximum-likelihood loss weighting
        4. Ensemble-based uncertainty estimation
    """

    def __init__(
        self,
        K_epsilon: float = 0.78,
        K_T: float = 7.22e-6,
        noise_std_T: float = 0.5,
        noise_std_eps: float = 5.0e-6,
        noise_std_lambda: float = 1.0e-12,
        lambda_B: float = 1550.0e-9,
    ):
        super().__init__()
        self.K_epsilon = K_epsilon
        self.K_T = K_T
        self.lambda_B = lambda_B
        self.noise_std_T = noise_std_T
        self.noise_std_eps = noise_std_eps
        self.noise_std_lambda = noise_std_lambda

    def condition_analysis(self) -> Dict[str, float]:
        """
        Analyse the condition of the FBG decoupling problem.

        The sensitivity matrix A = [K_ε, K_T] maps (ε, T) → Δλ/λ_B.
        Since A is a row vector (1×2), the problem is underdetermined.

        The ratio K_T/K_ε determines how much temperature vs strain
        contributes to the measured signal.
        """
        ratio = self.K_T / self.K_epsilon

        A = torch.tensor([[self.K_epsilon, self.K_T]])
        _, S, _ = torch.linalg.svd(A)
        singular_value = S[0].item()

        T_for_1pm = 1e-12 / (self.lambda_B * self.K_T)
        eps_for_1pm = 1e-12 / (self.lambda_B * self.K_epsilon)

        return {
            "K_T_over_K_epsilon": ratio,
            "singular_value": singular_value,
            "T_sensitivity_per_pm": T_for_1pm,
            "epsilon_sensitivity_per_pm": eps_for_1pm,
            "dominance": "strain" if self.K_epsilon > self.K_T * 1e4 else "comparable",
        }

    def tikhonov_regularisation(
        self,
        T_hat: torch.Tensor,
        epsilon_hat: torch.Tensor,
        alpha_T: float = 1.0,
        alpha_eps: float = 1.0,
    ) -> torch.Tensor:
        """
        Tikhonov regularisation: α_T·||T̂||² + α_eps·||ε̂||².

        Simple L2 penalty that prevents the ill-posed inverse problem
        from producing unreasonably large estimates. Both branches are
        treated equally since model outputs are in normalized space.
        """
        reg_T = alpha_T * T_hat.pow(2).mean()
        reg_eps = alpha_eps * epsilon_hat.pow(2).mean()
        return reg_T + reg_eps

    def maximum_likelihood_weights(self) -> Dict[str, float]:
        """
        Compute optimal loss weights from noise statistics (MLE framing).

        Under Gaussian noise assumption, the log-likelihood gives:
            w_T = 1 / (2σ_T²)
            w_ε = 1 / (2σ_ε²)
            w_λ = 1 / (2σ_λ²)
        """
        return {
            "w_T": 1.0 / (2.0 * self.noise_std_T ** 2),
            "w_epsilon": 1.0 / (2.0 * self.noise_std_eps ** 2),
            "w_lambda": 1.0 / (2.0 * self.noise_std_lambda ** 2),
        }

    def weighted_data_loss(
        self,
        T_hat: torch.Tensor,
        T_true: torch.Tensor,
        epsilon_hat: torch.Tensor,
        epsilon_true: torch.Tensor,
    ) -> torch.Tensor:
        """
        MLE-weighted reconstruction loss.

        L = (T̂ − T*)² / (2σ_T²) + (ε̂ − ε*)² / (2σ_ε²)
        """
        loss_T = (T_hat - T_true).pow(2).mean() / (2.0 * self.noise_std_T ** 2)
        loss_eps = (epsilon_hat - epsilon_true).pow(2).mean() / (2.0 * self.noise_std_eps ** 2)
        return loss_T + loss_eps

    @staticmethod
    def ensemble_uncertainty(
        predictions: list[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """
        Estimate uncertainty from an ensemble of model predictions.

        Parameters
        ----------
        predictions : list of dicts, each with 'T_hat' and 'epsilon_hat' keys.

        Returns
        -------
        dict with mean and std for each quantity.
        """
        T_stack = torch.stack([p["T_hat"] for p in predictions])  # (E, B, L, 1)
        eps_stack = torch.stack([p["epsilon_hat"] for p in predictions])

        return {
            "T_mean": T_stack.mean(dim=0),
            "T_std": T_stack.std(dim=0),
            "epsilon_mean": eps_stack.mean(dim=0),
            "epsilon_std": eps_stack.std(dim=0),
        }


if __name__ == "__main__":
    dec = InverseDecoupler()
    cond = dec.condition_analysis()
    print("Condition analysis:")
    for k, v in cond.items():
        print(f"  {k}: {v}")

    mle = dec.maximum_likelihood_weights()
    print("\nMLE weights:")
    for k, v in mle.items():
        print(f"  {k}: {v:.4e}")

    T_hat = torch.randn(4, 128, 1) * 5.0
    eps_hat = torch.randn(4, 128, 1) * 1e-4
    reg = dec.tikhonov_regularisation(T_hat, eps_hat)
    print(f"\nTikhonov reg: {reg.item():.4e}")
    print("InverseDecoupler OK")
