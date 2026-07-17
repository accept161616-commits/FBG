"""
Dual-branch RWKV-7 with Cross-Gating for FBG-PhysNet.

I run independent thermal and strain RWKV stacks and exchange boundary
information through learnable Cross-Gating before the prediction heads.
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional

from .rwkv_backbone import RWKV_Encoder
from .rwkv7_backbone import RWKV7_Encoder
from .fourier_embedding import FourierFeatureEmbedding, MultiScaleFourierEmbedding


class CrossGating(nn.Module):
    """
    Cross-gating module for bidirectional information exchange.

    Parameters
    ----------
    d_model : int
        Hidden dimension of each branch.
    num_layers : int
        Number of cross-gating layers (stacked refinement).
    """

    def __init__(self, d_model: int, num_layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                "gate_T": nn.Sequential(
                    nn.Linear(d_model * 2, d_model),
                    nn.Sigmoid(),
                ),
                "gate_eps": nn.Sequential(
                    nn.Linear(d_model * 2, d_model),
                    nn.Sigmoid(),
                ),
                "ln_T": nn.LayerNorm(d_model),
                "ln_eps": nn.LayerNorm(d_model),
            }))

    def forward(
        self, h_T: torch.Tensor, h_eps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        h_T   : (B, L, D) — thermal branch hidden states
        h_eps : (B, L, D) — strain branch hidden states

        Returns
        -------
        h_T_out, h_eps_out : (B, L, D) each — gated outputs
        """
        for layer in self.layers:
            concat = torch.cat([h_T, h_eps], dim=-1)  # (B, L, 2D)
            g_T = layer["gate_T"](concat)    # (B, L, D)
            g_eps = layer["gate_eps"](concat)

            h_T_new = g_T * h_T + (1 - g_T) * h_eps
            h_eps_new = g_eps * h_eps + (1 - g_eps) * h_T

            h_T = layer["ln_T"](h_T_new)
            h_eps = layer["ln_eps"](h_eps_new)

        return h_T, h_eps


class PredictionHead(nn.Module):
    """MLP head mapping hidden features to a scalar output."""

    def __init__(self, d_model: int, hidden_dim: int = 64, output_dim: int = 1):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(h)


class MultiScaleTemporalFusion(nn.Module):
    """
    Multi-scale temporal fusion module for short/long dynamics.

    The module applies several temporal convolutions with different kernel
    sizes and blends them with an input-dependent soft gate:

        z_k = Conv1D_k(x),  k in {k1, k2, ...}
        w = softmax(W_g x)
        x_fused = x + sum_k w_k * z_k

    This helps the model capture both sharp transients and slow thermal drift.
    """

    def __init__(
        self,
        d_model: int,
        kernel_sizes: Tuple[int, ...] = (3, 7, 15),
        dropout: float = 0.0,
    ):
        super().__init__()
        ks = tuple(int(k) for k in kernel_sizes if int(k) > 1 and int(k) % 2 == 1)
        if not ks:
            ks = (3, 7, 15)

        self.paths = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=k, padding=k // 2, bias=False),
                nn.GELU(),
                nn.Conv1d(d_model, d_model, kernel_size=1, bias=False),
            )
            for k in ks
        ])
        self.gate = nn.Linear(d_model, len(self.paths), bias=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        x_c = x.transpose(1, 2)  # (B, D, L)
        multi = [p(x_c).transpose(1, 2) for p in self.paths]  # list[(B, L, D)]
        stack = torch.stack(multi, dim=-1)  # (B, L, D, K)

        # Input-dependent mixture weights per time step.
        weights = torch.softmax(self.gate(x), dim=-1).unsqueeze(2)  # (B, L, 1, K)
        fused = (stack * weights).sum(dim=-1)  # (B, L, D)
        return self.norm(x + self.dropout(fused))


class DualBranchRWKV(nn.Module):
    """
    Dual-branch RWKV network for T/ε decoupling from FBG Δλ signals.

    Parameters
    ----------
    d_input : int
        Raw input dimension (1 for scalar Δλ, or after Fourier embedding).
    d_model : int
        RWKV hidden dimension.
    thermal_layers : int
        Number of RWKV blocks in thermal branch.
    strain_layers : int
        Number of RWKV blocks in strain branch.
    d_ff : int
        Channel-mix feed-forward dimension.
    cross_gate_layers : int
        Number of cross-gating refinement layers.
    head_hidden : int
        Hidden dim for prediction heads.
    fourier_freqs : int
        Number of Fourier features (0 to disable).
    fourier_sigma : float
        Fourier feature scale.
    enable_temporal_fusion : bool
        Enable multi-scale temporal fusion before branch encoders.
    temporal_kernel_sizes : tuple[int]
        Temporal kernels used by the fusion module (odd values only).
    dropout : float
        Dropout rate.
    """

    def __init__(
        self,
        d_input: int = 1,
        d_model: int = 128,
        thermal_layers: int = 3,
        strain_layers: int = 3,
        d_ff: int = 512,
        cross_gate_layers: int = 2,
        head_hidden: int = 64,
        fourier_freqs: int = 64,
        fourier_sigma: float = 10.0,
        enable_temporal_fusion: bool = True,
        temporal_kernel_sizes: Tuple[int, ...] = (3, 7, 15),
        dropout: float = 0.0,
        use_rwkv7: bool = False,       # ← RWKV-7 "Goose" matrix-state backbone
        rwkv7_num_heads: int = 4,      # ← heads for multi-head matrix state
    ):
        super().__init__()

        # Fourier feature embedding (shared)
        if fourier_freqs > 0:
            self.fourier = MultiScaleFourierEmbedding(
                input_dim=d_input,
                num_frequencies_per_scale=fourier_freqs // 4,
                sigmas=[1.0, 5.0, 10.0, 50.0],
                include_input=True,
            )
            embed_dim = self.fourier.output_dim
        else:
            self.fourier = None
            embed_dim = d_input

        if enable_temporal_fusion:
            self.temporal_fusion = MultiScaleTemporalFusion(
                d_model=embed_dim,
                kernel_sizes=temporal_kernel_sizes,
                dropout=dropout,
            )
        else:
            self.temporal_fusion = None

        # Q-FiLM: heat-rate conditioning (Feature-wise Linear Modulation)
        # Maps normalised Q(t) -> (gamma, beta) to scale/shift Fourier embedding.
        # Identity init (gamma_bias=1, beta_bias=0): no-op at start; warm-start safe.
        self.q_film = nn.Linear(1, embed_dim * 2, bias=True)
        nn.init.zeros_(self.q_film.weight)
        nn.init.constant_(self.q_film.bias[:embed_dim], 1.0)  # gamma = 1
        nn.init.zeros_(self.q_film.bias[embed_dim:])           # beta  = 0

        # Select backbone: RWKV-7 (matrix state, Formulas 31-32) or v6 (vector state)
        self.use_rwkv7 = use_rwkv7
        EncoderClass = RWKV7_Encoder if use_rwkv7 else RWKV_Encoder
        encoder_kwargs = dict(d_input=embed_dim, d_model=d_model, d_ff=d_ff, dropout=dropout)
        if use_rwkv7:
            encoder_kwargs["num_heads"] = rwkv7_num_heads

        self.thermal_encoder = EncoderClass(
            num_layers=thermal_layers, **encoder_kwargs,
        )
        self.strain_encoder = EncoderClass(
            num_layers=strain_layers, **encoder_kwargs,
        )

        # Cross-gating for inter-branch communication
        self.cross_gate = CrossGating(d_model, cross_gate_layers)

        # Prediction heads
        self.head_T = PredictionHead(d_model, head_hidden, output_dim=1)
        self.head_eps = PredictionHead(d_model, head_hidden, output_dim=1)

    def encode(self, x: torch.Tensor, q: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode input signal through both branches.

        Parameters
        ----------
        x : (B, L, d_input) — raw FBG Δλ signal

        Returns
        -------
        h_T, h_eps : (B, L, d_model) — hidden states before heads
        """
        if self.fourier is not None:
            x = self.fourier(x)  # (B, L, embed_dim)
        if q is not None:
            # Per-batch z-score normalise Q to stabilise scale across drive cycles
            q_mu  = q.mean(dim=(0, 1), keepdim=True).detach()
            q_std = q.std(dim=(0, 1), keepdim=True).clamp(min=1e-8).detach()
            q_n   = (q - q_mu) / q_std                  # (B, L, 1)
            film  = self.q_film(q_n)                     # (B, L, 2*embed_dim)
            gamma, beta = film.chunk(2, dim=-1)
            x = (1.0 + gamma) * x + beta                # FiLM: scale + shift
        if self.temporal_fusion is not None:
            x = self.temporal_fusion(x)

        h_T = self.thermal_encoder(x)    # (B, L, d_model)
        h_eps = self.strain_encoder(x)   # (B, L, d_model)

        h_T, h_eps = self.cross_gate(h_T, h_eps)

        return h_T, h_eps

    def forward(self, x: torch.Tensor, q: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Full forward pass: Δλ → (T̂, ε̂).

        Parameters
        ----------
        x : (B, L, d_input)

        Returns
        -------
        dict with keys:
            'T_hat'       : (B, L, 1) — predicted temperature change
            'epsilon_hat' : (B, L, 1) — predicted strain
            'h_T'         : (B, L, d_model) — thermal hidden states
            'h_eps'       : (B, L, d_model) — strain hidden states
        """
        h_T, h_eps = self.encode(x, q)

        T_hat = self.head_T(h_T)          # (B, L, 1)
        epsilon_hat = self.head_eps(h_eps) # (B, L, 1)

        return {
            "T_hat": T_hat,
            "epsilon_hat": epsilon_hat,
            "h_T": h_T,
            "h_eps": h_eps,
        }

    def freeze_thermal(self):
        """Freeze thermal branch (for Stage 2 strain pre-training)."""
        for p in self.thermal_encoder.parameters():
            p.requires_grad = False
        for p in self.head_T.parameters():
            p.requires_grad = False

    def freeze_strain(self):
        """Freeze strain branch (for Stage 1 thermal pre-training)."""
        for p in self.strain_encoder.parameters():
            p.requires_grad = False
        for p in self.head_eps.parameters():
            p.requires_grad = False

    def unfreeze_all(self):
        """Unfreeze everything (for Stage 3 joint fine-tuning)."""
        for p in self.parameters():
            p.requires_grad = True

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    B, L = 4, 128
    model = DualBranchRWKV(
        d_input=1, d_model=128,
        thermal_layers=3, strain_layers=3,
        d_ff=512, cross_gate_layers=2,
        head_hidden=64, fourier_freqs=64,
    )

    x = torch.randn(B, L, 1)  # Δλ signal
    out = model(x)

    print(f"Input: {x.shape}")
    print(f"T_hat: {out['T_hat'].shape}")
    print(f"epsilon_hat: {out['epsilon_hat'].shape}")
    print(f"h_T: {out['h_T'].shape}")
    print(f"h_eps: {out['h_eps'].shape}")
    print(f"Total params: {model.count_parameters():,}")
    print(f"  Thermal encoder: {model.thermal_encoder.count_parameters():,}")
    print(f"  Strain encoder: {model.strain_encoder.count_parameters():,}")

    model.freeze_strain()
    print(f"After freeze_strain, trainable: {model.count_parameters():,}")
    model.unfreeze_all()
    print(f"After unfreeze_all, trainable: {model.count_parameters():,}")
    print("DualBranchRWKV OK")
