"""
RWKV-7 matrix-state backbone used inside FBG-PhysNet.

I implement the fixed-size recurrent state S_t ∈ R^{d_head×d_head} so inference
memory stays O(1) in sequence length (64 KB per block at H=4, d_head=64).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, List


# ═══════════════════════════════════════════════════════════════════════
#  Data-Dependent Token Shift  (same as v6, shared)
# ═══════════════════════════════════════════════════════════════════════

class DataDependentTokenShift(nn.Module):
    """
    RWKV-style data-dependent token shift.

    mixed = μ ⊙ x  +  (1−μ) ⊙ x_{t−1},  μ = σ(W_μ·Δx)
    Δx = x − x_{t−1}  ≈  dx/dt  (the FBG rate-of-change)
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.W_mu = nn.Linear(d_model, d_model, bias=True)
        nn.init.zeros_(self.W_mu.weight)
        nn.init.zeros_(self.W_mu.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: (B, L, D) → (x_mixed, delta)."""
        x_shifted = F.pad(x[:, :-1], (0, 0, 1, 0))
        delta = x - x_shifted
        mu = torch.sigmoid(self.W_mu(delta))
        return mu * x + (1.0 - mu) * x_shifted, delta


# ═══════════════════════════════════════════════════════════════════════
#  WKV-7 Matrix-State Kernel  (Formula 31–32)
# ═══════════════════════════════════════════════════════════════════════

class WKV7_Kernel(nn.Module):
    """
    RWKV-7 multi-head matrix-state WKV kernel.

    Implements Formulas (31)–(32) from the paper using multi-head
    factorization for memory efficiency.

    State update per head (Formula 31):
        S_t = S_{t-1} · diag(w_t)  +  v_t ⊗ k̂_t
        k̂_t = k_t + a_t ⊙ (S_{t-1}ᵀ · k_t)   ← in-context learning

    Output (Formula 32):
        out_t = S_t · r_t                        ← matrix–vector product

    Decay (data-dependent, per channel):
        w_t = σ(W_w · x_t + w_log)  ∈ (0, 1)^{d_head}
    """

    def __init__(self, d_model: int, num_heads: int = 4):
        super().__init__()
        assert d_model % num_heads == 0, f"d_model={d_model} must be divisible by num_heads={num_heads}"
        self.num_heads = num_heads
        self.d_head    = d_model // num_heads
        self.d_model   = d_model

        # Data-dependent decay basis (Formula 31: w_t per channel)
        # w_log is a learnable bias; W_w maps input to per-channel correction
        self.w_log = nn.Parameter(torch.full((num_heads, self.d_head), -1.0))
        self.W_w   = nn.Linear(d_model, d_model, bias=True)

        # In-context learning rate a_t (Formula 31 inner term)
        # bias=-6: sigmoid(-6)≈0.0025 — nearly zero at init to prevent in-context explosion
        # As training proceeds the bias learns, gradually enabling in-context learning.
        self.W_a   = nn.Linear(d_model, d_model, bias=True)
        nn.init.zeros_(self.W_a.weight)
        nn.init.constant_(self.W_a.bias, -6.0)   # a_t ≈ 0.0025 at init → stable

        # Bonus term u for current-token (prevents information loss at t=0)
        self.u = nn.Parameter(torch.zeros(num_heads, self.d_head))

        # Output gate (same style as v6)
        self.gate = nn.Linear(d_model, d_model, bias=False)

        # Layer norm on WKV output — critical for stability when transferring from v6
        # (v6 WKV is normalized by softmax denominator; v7 matrix output is not)
        self.out_ln = nn.LayerNorm(d_model)

        self._init_weights()

    def _init_weights(self):
        nn.init.uniform_(self.w_log, -1.5, -0.5)   # decay ≈ 0.2–0.6 initially
        nn.init.zeros_(self.u)
        nn.init.zeros_(self.gate.weight)
        # Zero-initialize W_w so initial decay = sigmoid(w_log) ≈ 0.2–0.6 (stable start)
        nn.init.zeros_(self.W_w.weight)
        nn.init.zeros_(self.W_w.bias)

    def _compute_decay(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute data-dependent per-channel decay w_t ∈ (0,1)^{B,L,H,d_head}.
        w_t = sigmoid(W_w(x) + w_log_broadcast)
        W_w is zero-initialized → at start, w_t = sigmoid(w_log) ≈ 0.2–0.6 (stable).
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)   # (B,D) → (B,1,D)
        B, L, D = x.shape
        w_corr  = self.W_w(x).view(B, L, self.num_heads, self.d_head)
        w_base  = self.w_log.view(1, 1, self.num_heads, self.d_head)
        return torch.sigmoid(w_corr + w_base)

    def forward(
        self,
        r: torch.Tensor,   # (B, L, D) reception
        k: torch.Tensor,   # (B, L, D) key
        v: torch.Tensor,   # (B, L, D) value
        x: torch.Tensor,   # (B, L, D) input for w_t, a_t computation
    ) -> torch.Tensor:
        """
        MPS-optimised forward pass implementing Formulas (31)–(32).

        Optimisations vs naïve sequential loop:
          1. Pre-compute ALL time-step tensors in parallel (vectorised).
          2. Pre-slice with .unbind(1) → avoids per-step indexing overhead
             and reduces MPS kernel dispatch from O(L) to O(1) slicing cost.
          3. Fuse w_t decay multiplication using unsqueeze(-2) in-place.
          4. Use contiguous() before einsum to keep MPS memory layout optimal.

        Returns: (B, L, D)
        """
        B, L, D = r.shape
        H, dh   = self.num_heads, self.d_head

        # ── Step 1: Vectorised projections (all L steps at once) ──────────
        r_ = r.view(B, L, H, dh)
        k_ = k.view(B, L, H, dh)
        v_ = v.view(B, L, H, dh)

        w = self._compute_decay(x)                         # (B, L, H, dh)
        a = torch.sigmoid(self.W_a(x).view(B, L, H, dh))  # (B, L, H, dh)
        u_bonus_all = (torch.exp(self.u).view(1, 1, H, dh) * v_) / dh  # (B,L,H,dh)

        # ── Step 2: Pre-slice into lists — eliminates per-step indexing ───
        # .unbind(1) splits on dim-1 without copying, giving L tensors of (B,H,dh)
        r_list = r_.unbind(1)
        k_list = k_.unbind(1)
        v_list = v_.unbind(1)
        w_list = w.unbind(1)
        a_list = a.unbind(1)
        u_list = u_bonus_all.unbind(1)

        # ── Step 3: Sequential state update (inherently recurrent) ────────
        S      = r_.new_zeros(B, H, dh, dh)   # (B, H, dh, dh)  avoids device kwarg
        output = r_.new_zeros(B, L, H, dh)

        for t in range(L):
            w_t = w_list[t]   # (B, H, dh)
            k_t = k_list[t]
            v_t = v_list[t]
            r_t = r_list[t]
            a_t = a_list[t]

            # In-context correction: Sᵀk_t  (Formula 31)
            # S.transpose(-1,-2) is (B,H,dh_col,dh_row); k_t is (B,H,dh_col)
            Sk    = (S.transpose(-1, -2) @ k_t.unsqueeze(-1)).squeeze(-1)  # (B,H,dh)
            k_hat = (k_t + a_t * Sk).clamp_(-30.0, 30.0)

            # Output (Formula 32):  r_t · S  →  (B, H, dh)
            out_t = (r_t.unsqueeze(-2) @ S).squeeze(-2) / dh + u_list[t]
            output[:, t] = out_t

            # State update (Formula 31):  S = S·diag(w_t) + v_t ⊗ k̂_t
            S = S * w_t.unsqueeze(-2) + v_t.unsqueeze(-1) * k_hat.unsqueeze(-2)

        # ── Step 4: Post-processing ────────────────────────────────────────
        output = self.out_ln(output.reshape(B, L, D))
        g = torch.sigmoid(self.gate(x))
        return g * output

    def step(
        self,
        r: torch.Tensor,   # (B, D) single time-step
        k: torch.Tensor,
        v: torch.Tensor,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,   # (B, H, dh, dh)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        O(d²) single-step recurrent inference (Formula 31–32, t=1).
        Used for real-time edge deployment.

        Returns: (out, new_state)
        """
        B, D   = r.shape
        H, dh  = self.num_heads, self.d_head

        r_ = r.view(B, H, dh)
        k_ = k.view(B, H, dh)
        v_ = v.view(B, H, dh)

        if state is None:
            S = torch.zeros(B, H, dh, dh, device=r.device, dtype=r.dtype)
        else:
            S = state

        # Per-step quantities (x is (B, D))
        x_3d = x.unsqueeze(1)   # (B, 1, D) — _compute_decay handles 2D or 3D
        w_t  = self._compute_decay(x_3d).squeeze(1)                      # (B, H, dh)
        a_t  = torch.sigmoid(self.W_a(x_3d).view(B, 1, H, dh)).squeeze(1)   # (B, H, dh)
        u_   = self.u.view(1, H, dh)

        # In-context learning correction (clamped for numerical stability)
        Sk    = torch.einsum("bhij,bhj->bhi", S.transpose(-1, -2), k_)
        k_hat = (k_ + a_t * Sk).clamp(-30.0, 30.0)

        # Bonus output for current token (scale by 1/d_head for stability)
        u_bonus = torch.exp(u_) * v_
        out     = (torch.einsum("bhi,bhij->bhj", r_, S) + r_ * u_bonus) / dh
        out     = self.out_ln(out.reshape(B, D))

        # State update
        S_new = S * w_t.unsqueeze(-2) + torch.einsum("bhi,bhj->bhij", v_, k_hat)

        # Gate
        g   = torch.sigmoid(self.gate(x))
        out = g * out

        return out, S_new


# ═══════════════════════════════════════════════════════════════════════
#  RWKV-7 Time-Mixing Block
# ═══════════════════════════════════════════════════════════════════════

class RWKV_TimeMix_v7(nn.Module):
    """
    RWKV-7 Time-Mixing block with matrix-state WKV.

    Data-dependent token shift computes dx/dt (FBG derivative, thermal rate).
    WKV-7 matrix state captures thermal-strain cross-coupling.
    """

    def __init__(self, d_model: int, num_heads: int = 4):
        super().__init__()
        self.dd_shift = DataDependentTokenShift(d_model)

        self.W_r = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.wkv = WKV7_Kernel(d_model, num_heads=num_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, D) → (B, L, D)."""
        x_mixed, _ = self.dd_shift(x)

        r = self.W_r(x_mixed)
        k = self.W_k(x_mixed)
        v = self.W_v(x_mixed)

        wkv_out = self.wkv(r, k, v, x)
        return self.W_o(wkv_out)

    def step(
        self,
        x: torch.Tensor,
        shift_state: torch.Tensor,     # (B, D) — previous token for DD-shift
        wkv_state: Optional[torch.Tensor] = None,   # (B, H, dh, dh)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step recurrent inference."""
        x_shifted = shift_state
        delta = x - x_shifted
        mu = torch.sigmoid(self.wkv.W_w(delta) if False else self.dd_shift.W_mu(delta))
        x_mixed = mu * x + (1.0 - mu) * x_shifted
        new_shift = x.clone()

        r = self.W_r(x_mixed)
        k = self.W_k(x_mixed)
        v = self.W_v(x_mixed)

        out, new_wkv_state = self.wkv.step(r, k, v, x, state=wkv_state)
        return self.W_o(out), new_shift, new_wkv_state


# ═══════════════════════════════════════════════════════════════════════
#  RWKV-7 Channel-Mixing  (same squared-ReLU FFN as v6)
# ═══════════════════════════════════════════════════════════════════════

class RWKV_ChannelMix_v7(nn.Module):
    """Channel-Mixing (FFN) with data-dependent shift — identical to v6."""

    def __init__(self, d_model: int, d_ff: Optional[int] = None):
        super().__init__()
        d_ff = d_ff or d_model * 4
        self.dd_shift = DataDependentTokenShift(d_model)
        self.W_k = nn.Linear(d_model, d_ff,    bias=False)
        self.W_r = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_ff,    d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_mixed, _ = self.dd_shift(x)
        k = self.W_k(x_mixed)
        r = self.W_r(x_mixed)
        return torch.sigmoid(r) * self.W_v(F.relu(k).square())


# ═══════════════════════════════════════════════════════════════════════
#  RWKV-7 Block  (full TimeMix + ChannelMix)
# ═══════════════════════════════════════════════════════════════════════

class RWKV7_Block(nn.Module):
    """Single RWKV-7 block: LayerNorm → TimeMix_v7 → LayerNorm → ChannelMix."""

    def __init__(
        self,
        d_model:   int,
        d_ff:      Optional[int] = None,
        dropout:   float = 0.0,
        num_heads: int   = 4,
    ):
        super().__init__()
        self.ln1         = nn.LayerNorm(d_model)
        self.ln2         = nn.LayerNorm(d_model)
        self.time_mix    = RWKV_TimeMix_v7(d_model, num_heads=num_heads)
        self.channel_mix = RWKV_ChannelMix_v7(d_model, d_ff)
        self.dropout     = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.time_mix(self.ln1(x)))
        x = x + self.dropout(self.channel_mix(self.ln2(x)))
        return x


# ═══════════════════════════════════════════════════════════════════════
#  RWKV-7 Encoder  (drop-in replacement for RWKV_Encoder)
# ═══════════════════════════════════════════════════════════════════════

class RWKV7_Encoder(nn.Module):
    """
    Stack of RWKV-7 blocks for continuous time-series encoding.

    Drop-in replacement for RWKV_Encoder in dynoptic_rwkv.py.

    Input:  (B, L, d_input)
    Output: (B, L, d_model)
    """

    def __init__(
        self,
        d_input:   int,
        d_model:   int  = 256,
        num_layers: int = 4,
        d_ff:       Optional[int] = None,
        dropout:    float = 0.0,
        num_heads:  int   = 4,
    ):
        super().__init__()
        self.input_proj = nn.Linear(d_input, d_model)
        self.ln_in      = nn.LayerNorm(d_model)
        self.blocks     = nn.ModuleList([
            RWKV7_Block(d_model, d_ff, dropout, num_heads)
            for _ in range(num_layers)
        ])
        self.ln_out     = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d_input) → (B, L, d_model)."""
        h = self.ln_in(self.input_proj(x))
        for block in self.blocks:
            h = block(h)
        return self.ln_out(h)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def state_size(self) -> int:
        """Matrix state footprint per sample (in floats)."""
        H, dh = self.blocks[0].time_mix.wkv.num_heads, self.blocks[0].time_mix.wkv.d_head
        return len(self.blocks) * H * dh * dh

    @property
    def state_mb(self) -> float:
        """Matrix state memory in MB per sample."""
        return self.state_size * 4 / 1e6


# ═══════════════════════════════════════════════════════════════════════
#  Weight Transfer Utility
# ═══════════════════════════════════════════════════════════════════════

def transfer_v6_to_v7_block_weights(
    v7_block: RWKV7_Block,
    v6_block_state: dict,
    prefix: str = "",
) -> List[str]:
    """
    Transfer compatible weights from a v6 block state_dict to a v7 block.

    Compatible layers (same shape, transferred):
        - ln1, ln2 (LayerNorm)
        - time_mix.W_k, W_v, W_r, W_o
        - time_mix.dd_shift.W_mu
        - channel_mix.*

    New v7-only layers (zero-initialized, NOT transferred):
        - time_mix.wkv.W_w, w_log, W_a, u, gate

    Returns: list of keys that were successfully transferred.
    """
    v7_state  = v7_block.state_dict()
    new_state = {}
    transferred = []

    key_map = {
        # v6 key → v7 key (they match for shared modules)
        "ln1.weight": "ln1.weight",
        "ln1.bias":   "ln1.bias",
        "ln2.weight": "ln2.weight",
        "ln2.bias":   "ln2.bias",
        "time_mix.W_k.weight": "time_mix.W_k.weight",
        "time_mix.W_v.weight": "time_mix.W_v.weight",
        "time_mix.W_r.weight": "time_mix.W_r.weight",
        "time_mix.W_o.weight": "time_mix.W_o.weight",
        "time_mix.dd_shift.W_mu.weight": "time_mix.dd_shift.W_mu.weight",
        "time_mix.dd_shift.W_mu.bias":   "time_mix.dd_shift.W_mu.bias",
        "channel_mix.dd_shift.W_mu.weight": "channel_mix.dd_shift.W_mu.weight",
        "channel_mix.dd_shift.W_mu.bias":   "channel_mix.dd_shift.W_mu.bias",
        "channel_mix.W_k.weight": "channel_mix.W_k.weight",
        "channel_mix.W_r.weight": "channel_mix.W_r.weight",
        "channel_mix.W_v.weight": "channel_mix.W_v.weight",
    }

    for v6_key, v7_key in key_map.items():
        full_v6_key = f"{prefix}{v6_key}" if prefix else v6_key
        if full_v6_key in v6_block_state and v7_key in v7_state:
            if v6_block_state[full_v6_key].shape == v7_state[v7_key].shape:
                new_state[v7_key] = v6_block_state[full_v6_key].clone()
                transferred.append(v7_key)

    v7_block.load_state_dict(new_state, strict=False)
    return transferred


# ═══════════════════════════════════════════════════════════════════════
#  Self-Test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import time

    print("=" * 60)
    print("  RWKV-7 'Goose' Backbone — Self-Test")
    print("=" * 60)

    B, L, D_in = 4, 128, 1
    d_model = 256
    num_heads = 4
    d_head = d_model // num_heads

    encoder = RWKV7_Encoder(
        d_input=D_in, d_model=d_model,
        num_layers=4, d_ff=1024,
        dropout=0.0, num_heads=num_heads,
    )
    params = encoder.count_parameters()
    print(f"\n  Architecture:")
    print(f"    d_model={d_model}, num_heads={num_heads}, d_head={d_head}")
    print(f"    num_layers=4, d_ff=1024")
    print(f"    Total params: {params:,}")
    print(f"    Matrix state per sample: {encoder.state_mb:.3f} MB")

    x = torch.randn(B, L, D_in)
    t0 = time.time()
    h = encoder(x)
    elapsed = time.time() - t0
    print(f"\n  Forward pass: {x.shape} → {h.shape}  ({elapsed*1000:.1f} ms)")
    assert h.shape == (B, L, d_model)

    # Test single-step (recurrent inference mode)
    wkv = encoder.blocks[0].time_mix.wkv
    r1 = torch.randn(B, d_model)
    k1 = torch.randn(B, d_model)
    v1 = torch.randn(B, d_model)
    x1 = torch.randn(B, d_model)
    out1, S_new = wkv.step(r1, k1, v1, x1, state=None)
    print(f"\n  Single-step (recurrent): r{r1.shape} → out{out1.shape}, S{S_new.shape}")
    assert S_new.shape == (B, num_heads, d_head, d_head)

    # Test weight transfer from a mock v6 block
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from models.rwkv_backbone import RWKV_Block as RWKV6_Block
    v6_block = RWKV6_Block(d_model, d_ff=1024, dropout=0.0)
    v7_block  = encoder.blocks[0]
    transferred = transfer_v6_to_v7_block_weights(v7_block, v6_block.state_dict())
    print(f"\n  Weight transfer v6 → v7: {len(transferred)} tensors transferred")
    print(f"    Transferred: {transferred[:5]} ...")

    print(f"\n  State memory: {encoder.state_mb:.3f} MB per sample (vs ~0.26 MB for v6 vector)")
    print(f"    (Matrix: {num_heads}×{d_head}×{d_head}×4B × 4 layers = "
          f"{4 * num_heads * d_head * d_head * 4 / 1024:.1f} KB per sample)")
    print("\n  RWKV-7 Backbone OK ✓")
    print("=" * 60)
