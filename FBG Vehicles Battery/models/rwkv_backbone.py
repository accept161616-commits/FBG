"""
Legacy RWKV-v6 continuous-signal backbone.

I keep this module for ablation / transfer experiments. Production FBG-PhysNet
inference uses the RWKV-7 implementation in rwkv7_backbone.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class DataDependentTokenShift(nn.Module):
    """
    RWKV-v6 Data-Dependent Token Shift.

    Instead of fixed interpolation ratios mu ∈ (0,1), the mixing weights
    are computed as a function of the input:

        x_shifted = time_shift(x)
        delta = x - x_shifted          (≈ dx/dt, the local derivative)
        mu = sigmoid(W_mu · delta + b_mu)
        mixed = mu * x + (1 - mu) * x_shifted

    This is critical for battery physics: the network automatically attends
    to the RATE OF CHANGE of the FBG signal, which is the key precursor
    for thermal runaway and mechanical fatigue.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.W_mu = nn.Linear(d_model, d_model, bias=True)
        nn.init.zeros_(self.W_mu.weight)
        nn.init.zeros_(self.W_mu.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, L, D)
        Returns: (x_mixed, delta) where delta ≈ dx/dt
        """
        B, L, D = x.shape
        x_shifted = F.pad(x[:, :-1, :], (0, 0, 1, 0))  # shift right by 1

        delta = x - x_shifted
        mu = torch.sigmoid(self.W_mu(delta))
        x_mixed = mu * x + (1.0 - mu) * x_shifted

        return x_mixed, delta


class WKV_Kernel(nn.Module):
    """
    Weighted Key-Value attention kernel with exponential decay.

    Implements the full RWKV-v6 style WKV computation with numerically
    stable log-space accumulation.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.time_decay = nn.Parameter(torch.zeros(d_model))
        self.time_bonus = nn.Parameter(torch.zeros(d_model))
        nn.init.uniform_(self.time_decay, -1.0, 0.0)
        nn.init.uniform_(self.time_bonus, -0.5, 0.5)

    def forward(
        self, k: torch.Tensor, v: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parallel WKV computation.

        Parameters
        ----------
        k : (B, L, D) — keys
        v : (B, L, D) — values

        Returns
        -------
        wkv : (B, L, D)
        """
        B, L, D = k.shape
        w = -torch.exp(self.time_decay).unsqueeze(0).unsqueeze(0)
        u = self.time_bonus.unsqueeze(0).unsqueeze(0)

        output = torch.zeros_like(v)
        a = torch.zeros(B, D, device=k.device)
        b = torch.zeros(B, D, device=k.device)
        max_k = torch.full((B, D), -1e38, device=k.device)

        for t in range(L):
            kt = k[:, t]
            vt = v[:, t]

            max_k_new = torch.maximum(max_k + w.squeeze(0).squeeze(0), kt)
            e_old = torch.exp(max_k + w.squeeze(0).squeeze(0) - max_k_new)
            e_new = torch.exp(kt - max_k_new)

            a = a * e_old + e_new * vt
            b = b * e_old + e_new

            e_bonus = torch.exp(u.squeeze(0).squeeze(0) + kt - max_k_new)
            wkv_t = (a + e_bonus * vt) / (b + e_bonus).clamp(min=1e-12)

            output[:, t] = wkv_t
            max_k = max_k_new

        return output

    def step(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Single-step recurrent inference. O(d) per step.

        Parameters
        ----------
        k : (B, D)
        v : (B, D)
        state : (a, b, max_k) each (B, D)

        Returns
        -------
        wkv : (B, D)
        new_state : (a, b, max_k)
        """
        w = -torch.exp(self.time_decay).unsqueeze(0)
        u = self.time_bonus.unsqueeze(0)

        if state is None:
            a = torch.zeros_like(k)
            b = torch.zeros_like(k)
            max_k = torch.full_like(k, -1e38)
        else:
            a, b, max_k = state

        max_k_new = torch.maximum(max_k + w, k)
        e_old = torch.exp(max_k + w - max_k_new)
        e_new = torch.exp(k - max_k_new)

        a = a * e_old + e_new * v
        b = b * e_old + e_new

        e_bonus = torch.exp(u + k - max_k_new)
        wkv = (a + e_bonus * v) / (b + e_bonus).clamp(min=1e-12)

        return wkv, (a, b, max_k_new)


class RWKV_TimeMix_v6(nn.Module):
    """
    RWKV-v6 Time-Mixing block with data-dependent token shift.

    The data-dependent shift is the key innovation for battery signals:
    it adaptively computes dx/dt, allowing the network to directly
    attend to signal derivatives without explicit differentiation.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.dd_shift = DataDependentTokenShift(d_model)

        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_r = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.wkv = WKV_Kernel(d_model)

        self.gate = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, D) → (B, L, D)."""
        x_mixed, delta = self.dd_shift(x)

        k = self.W_k(x_mixed)
        v = self.W_v(x_mixed)
        r = self.W_r(x_mixed)

        r = torch.sigmoid(r)
        wkv = self.wkv(k, v)

        g = torch.sigmoid(self.gate(x))
        return self.W_o(g * r * wkv)


class RWKV_ChannelMix_v6(nn.Module):
    """
    RWKV-v6 Channel-Mixing (feed-forward) block with data-dependent shift.

    Uses squared-ReLU activation as in RWKV-v6 spec.
    """

    def __init__(self, d_model: int, d_ff: int | None = None):
        super().__init__()
        if d_ff is None:
            d_ff = d_model * 4

        self.dd_shift = DataDependentTokenShift(d_model)

        self.W_k = nn.Linear(d_model, d_ff, bias=False)
        self.W_r = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_mixed, _ = self.dd_shift(x)
        k = self.W_k(x_mixed)
        r = self.W_r(x_mixed)
        return torch.sigmoid(r) * self.W_v(F.relu(k).square())


class RWKV_Block(nn.Module):
    """Single RWKV-v6 block: LayerNorm → TimeMix_v6 → LayerNorm → ChannelMix_v6."""

    def __init__(self, d_model: int, d_ff: int | None = None, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.time_mix = RWKV_TimeMix_v6(d_model)
        self.channel_mix = RWKV_ChannelMix_v6(d_model, d_ff)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.time_mix(self.ln1(x)))
        x = x + self.dropout(self.channel_mix(self.ln2(x)))
        return x


class RWKV_Encoder(nn.Module):
    """
    Stack of RWKV-v6 blocks for continuous time-series encoding.

    Input:  (B, L, d_input)
    Output: (B, L, d_model)  — contextual hidden states
    """

    def __init__(
        self,
        d_input: int,
        d_model: int = 128,
        num_layers: int = 4,
        d_ff: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_proj = nn.Linear(d_input, d_model)
        self.ln_in = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList([
            RWKV_Block(d_model, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.ln_out = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d_input) → (B, L, d_model)."""
        h = self.ln_in(self.input_proj(x))
        for block in self.blocks:
            h = block(h)
        return self.ln_out(h)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    B, L, D_in = 4, 128, 1
    encoder = RWKV_Encoder(d_input=D_in, d_model=128, num_layers=4, d_ff=512)
    x = torch.randn(B, L, D_in)
    h = encoder(x)
    print(f"RWKV-v6 Encoder: {x.shape} → {h.shape}")
    print(f"Parameters: {encoder.count_parameters():,}")

    dd = DataDependentTokenShift(128)
    x_test = torch.randn(2, 64, 128)
    mixed, delta = dd(x_test)
    print(f"DD Token Shift: {x_test.shape} → mixed {mixed.shape}, delta {delta.shape}")

    wkv = WKV_Kernel(64)
    k = torch.randn(2, 1, 64)
    v = torch.randn(2, 1, 64)
    out, state = wkv.step(k.squeeze(1), v.squeeze(1))
    print(f"WKV step: k {k.squeeze(1).shape} → out {out.shape}")
    print("RWKV-v6 Backbone OK")
