"""Baseline sequence models used in the FBG-PhysNet manuscript comparison.

I implement BiLSTM, Transformer, TCN and PINN-MLP with the same window interface
as DynOpticRWKV so Table 1 comparisons stay fair.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_input(batch: dict) -> torch.Tensor:
    """Concatenate delta_lambda and per-batch-normalised Q(t) -> 2-channel input."""
    dl = batch["delta_lambda"]                                    # (B, W, 1)
    q  = batch.get("Q", None)
    if q is None:
        return dl
    q_mu  = q.mean(dim=(0, 1), keepdim=True)
    q_std = q.std(dim=(0, 1), keepdim=True).clamp(min=1e-8)
    return torch.cat([dl, (q - q_mu) / q_std], dim=-1)           # (B, W, 2)


# ─────────────────────────────────────────────────────────────
# 1. BiLSTM  (2-layer bidirectional LSTM)
# ─────────────────────────────────────────────────────────────
class BiLSTMBaseline(nn.Module):
    """Standard 2-layer Bidirectional LSTM for FBG decoupling."""

    def __init__(self, input_dim: int = 2, hidden_dim: int = 256,
                 num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.head_T   = nn.Linear(hidden_dim * 2, 1)
        self.head_eps = nn.Linear(hidden_dim * 2, 1)

    def forward(self, batch: dict) -> dict:
        x = _get_input(batch)               # (B, W, 2)
        h, _ = self.lstm(x)                 # (B, W, 2*hidden)
        h = self.norm(h)
        return {
            "T_hat":   self.head_T(h),      # (B, W, 1)
            "eps_hat": self.head_eps(h),
        }


# ─────────────────────────────────────────────────────────────
# 2. Vanilla Transformer  (Encoder-only, causal mask)
# ─────────────────────────────────────────────────────────────
class TransformerBaseline(nn.Module):
    """Standard Transformer encoder for FBG decoupling (O(n²) attention)."""

    def __init__(self, input_dim: int = 2, d_model: int = 256,
                 nhead: int = 4, num_layers: int = 4,
                 dim_feedforward: int = 512, dropout: float = 0.1,
                 window_size: int = 128):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_embed  = nn.Embedding(window_size + 1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
            norm_first=True,
        )
        self.encoder   = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm      = nn.LayerNorm(d_model)
        self.head_T    = nn.Linear(d_model, 1)
        self.head_eps  = nn.Linear(d_model, 1)
        self.window_size = window_size

    def forward(self, batch: dict) -> dict:
        x = _get_input(batch)                                  # (B, W, 2)
        B, W, _ = x.shape
        h = self.input_proj(x)                                 # (B, W, d)
        pos = torch.arange(W, device=x.device).unsqueeze(0)   # (1, W)
        h = h + self.pos_embed(pos)

        # causal mask so each step only sees past (matches RNN causal inference)
        mask = nn.Transformer.generate_square_subsequent_mask(W, device=x.device)
        h = self.encoder(h, mask=mask, is_causal=True)
        h = self.norm(h)
        return {
            "T_hat":   self.head_T(h),
            "eps_hat": self.head_eps(h),
        }


# ─────────────────────────────────────────────────────────────
# 3. PINN-MLP  (Physics-Informed MLP, no temporal memory)
# ─────────────────────────────────────────────────────────────
class PINNMLPBaseline(nn.Module):
    """
    Physics-Informed MLP: processes each time-step independently.
    Represents classical PINN approach (no sequence memory).
    Physics constraint: Δλ = K_ε·Δε + K_T·ΔT  enforced via loss.
    """

    def __init__(self, input_dim: int = 2, hidden_dim: int = 256,
                 num_layers: int = 6, dropout: float = 0.1,
                 K_eps: float = 1.209e-3, K_T: float = 1.120e-11):
        super().__init__()
        self.K_eps = K_eps
        self.K_T   = K_T

        layers = [nn.Linear(input_dim, hidden_dim), nn.GELU()]
        for _ in range(num_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim),
                       nn.LayerNorm(hidden_dim),
                       nn.GELU(),
                       nn.Dropout(dropout)]
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU()]
        self.backbone  = nn.Sequential(*layers)
        self.head_T    = nn.Linear(hidden_dim, 1)
        self.head_eps  = nn.Linear(hidden_dim, 1)

    def forward(self, batch: dict) -> dict:
        x = _get_input(batch)               # (B, W, 2)
        B, W, C = x.shape
        xf = x.reshape(B * W, C)
        h  = self.backbone(xf)
        T_hat   = self.head_T(h).reshape(B, W, 1)
        eps_hat = self.head_eps(h).reshape(B, W, 1)
        return {"T_hat": T_hat, "eps_hat": eps_hat}


# ─────────────────────────────────────────────────────────────
# 4. TCN  (Temporal Convolutional Network)
# ─────────────────────────────────────────────────────────────
class _TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size,
                               padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size,
                               padding=pad, dilation=dilation)
        self.norm1 = nn.LayerNorm(out_ch)
        self.norm2 = nn.LayerNorm(out_ch)
        self.drop  = nn.Dropout(dropout)
        self.skip  = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):                          # x: (B, C, W)
        # Causal conv: remove future padding
        out = self.conv1(x)[:, :, :x.size(2)]
        out = self.norm1(out.transpose(1, 2)).transpose(1, 2)
        out = F.gelu(out)
        out = self.drop(out)
        out = self.conv2(out)[:, :, :x.size(2)]
        out = self.norm2(out.transpose(1, 2)).transpose(1, 2)
        out = F.gelu(out)
        return self.drop(out) + self.skip(x)


class TCNBaseline(nn.Module):
    """Temporal Convolutional Network with exponentially growing dilation."""

    def __init__(self, input_dim: int = 2, hidden_dim: int = 128,
                 num_levels: int = 6, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        channels = [hidden_dim] * num_levels
        layers = []
        in_ch = input_dim
        for i, out_ch in enumerate(channels):
            layers.append(_TCNBlock(in_ch, out_ch, kernel_size,
                                    dilation=2 ** i, dropout=dropout))
            in_ch = out_ch
        self.network  = nn.Sequential(*layers)
        self.head_T   = nn.Conv1d(hidden_dim, 1, 1)
        self.head_eps = nn.Conv1d(hidden_dim, 1, 1)

    def forward(self, batch: dict) -> dict:
        x = _get_input(batch).transpose(1, 2)       # (B, 2, W)
        h = self.network(x)                          # (B, hidden, W)
        return {
            "T_hat":   self.head_T(h).transpose(1, 2),
            "eps_hat": self.head_eps(h).transpose(1, 2),
        }


# ─────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────
BASELINES = {
    "BiLSTM":      BiLSTMBaseline,
    "Transformer": TransformerBaseline,
    "PINN-MLP":    PINNMLPBaseline,
    "TCN":         TCNBaseline,
}
