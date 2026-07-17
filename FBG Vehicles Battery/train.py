"""FBG-PhysNet three-stage training entry point.

I train the dual-branch RWKV-7 model with the nine-term ECTM physics curriculum
described in our manuscript. The historical class name DynOpticRWKV is retained
for checkpoint compatibility.
"""
import argparse
import time
import sys
import json
import random
import math
import re
import shutil
import yaml
import torch
import torch.nn as nn
import numpy as np
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from pathlib import Path
from copy import deepcopy
from typing import Any, Dict, List, Optional
from datetime import datetime, timedelta

# ── MPS / Apple Silicon speed optimisations ───────────────────────────────
# TF32/BF16-style matmul on M-series GPU: ~2x faster for large matmuls
torch.set_float32_matmul_precision("high")
# Pre-warm MPS allocator to avoid first-batch latency spikes
if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    _mps_warmup = torch.zeros(1, device="mps")
    del _mps_warmup

# Stage3 ramp: only ramp fbg, pde, energy, soc, yield; keep smooth/rate constant
PHYSICS_KEYS = ["fbg", "pde", "energy", "soc_feasibility", "yield_strain"]

# #region agent log
DEBUG_LOG = Path(__file__).resolve().parent / ".cursor" / "debug.log"
def _dbg(msg: str, data: dict, hyp: str = ""):
    try:
        DEBUG_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(DEBUG_LOG, "a") as f:
            f.write(json.dumps({"location": "train.py", "message": msg, "data": data, "hypothesisId": hyp, "timestamp": int(time.time() * 1000)}) + "\n")
    except Exception:
        pass
# #endregion agent log

from models.dynoptic_rwkv import DynOpticRWKV
from data.fbg_signal_generator import FBGSignalGenerator, NoiseConfig
from data.ectm_simulator import ECTMConfig
from data.dataset import split_dataset, create_dataloaders
from data.interrogator_adapter import load_interrogator_samples

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# ═══════════════════════════════════════════════════════════════════════
#  Training History & Logging
# ═══════════════════════════════════════════════════════════════════════

class TrainingHistory:
    """Collect epoch metrics for logging and plotting."""

    def __init__(self, log_dir: Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.records: List[Dict] = []
        self.log_file = self.log_dir / "training_log.txt"

    def append(self, stage: int, epoch: int, metrics: Dict[str, float]):
        r = {"stage": stage, "epoch": epoch, **metrics}
        self.records.append(r)
        with open(self.log_file, "a") as f:
            f.write(json.dumps(r) + "\n")

    def get_series(self, stage: int, key: str):
        """Get epoch series for a given stage and metric key."""
        return [r[key] for r in self.records if r["stage"] == stage and key in r]


# ═══════════════════════════════════════════════════════════════════════
#  Training Progress Tracker
# ═══════════════════════════════════════════════════════════════════════

class TrainingDashboard:
    """Real-time training progress display with per-loss breakdown."""

    STAGE_NAMES = {1: "Thermal Pre-train", 2: "Strain Pre-train", 3: "Joint Fine-tuning"}
    LOSS_ORDER = ["total", "raw_total_loss", "normalized_fit_loss",
                  "data", "data_weighted", "hard_data_weighted", "data_T", "data_eps", "fbg_chi2_mean", "fbg_weighted",
                  "pde", "pde_weighted", "rate", "rate_weighted", "energy", "energy_weighted",
                  "smooth", "smooth_weighted", "soc_feasibility", "soc_feasibility_weighted",
                  "yield_strain_weighted", "tikhonov", "tikhonov_weighted",
                  "_pde_residual_abs_mean", "_energy_residual_abs_mean", "_Q_scale_mean", "_E_scale_mean"]

    def __init__(self, stage: int, total_epochs: int, total_batches: int):
        self.stage = stage
        self.total_epochs = total_epochs
        self.total_batches = total_batches
        self.stage_start = time.time()
        self.epoch_start = None
        self.best_val_loss = float("inf")
        self.epoch_times = []

    def stage_header(self, trainable: int, total: int):
        """Print decorated stage header."""
        name = self.STAGE_NAMES.get(self.stage, f"Stage {self.stage}")
        print(f"\n{'═' * 78}")
        print(f"  STAGE {self.stage}: {name}")
        print(f"  Parameters: {trainable:,} trainable / {total:,} total "
              f"({100*trainable/max(total,1):.1f}%)")
        print(f"  Epochs: {self.total_epochs}, Batches/epoch: {self.total_batches}")
        print(f"{'═' * 78}")
        print()

    def epoch_begin(self, epoch: int):
        self.epoch_start = time.time()
        self._current_epoch = epoch

    def batch_progress(self, batch_idx: int, batch_loss: float):
        """Show real-time batch progress bar."""
        pct = (batch_idx + 1) / self.total_batches
        bar_len = 30
        filled = int(bar_len * pct)
        bar = '█' * filled + '░' * (bar_len - filled)
        elapsed = time.time() - self.epoch_start
        eta_batch = elapsed / max(batch_idx + 1, 1) * (self.total_batches - batch_idx - 1)
        sys.stdout.write(
            f"\r  Epoch {self._current_epoch:>4d}/{self.total_epochs} "
            f"|{bar}| {100*pct:>5.1f}% "
            f"loss={batch_loss:.6f} "
            f"ETA: {eta_batch:.0f}s"
        )
        sys.stdout.flush()

    def epoch_end(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        lr: float,
        improved: bool,
    ):
        """Display comprehensive epoch summary."""
        elapsed = time.time() - self.epoch_start
        self.epoch_times.append(elapsed)

        # ETA for remaining epochs
        avg_time = sum(self.epoch_times[-10:]) / len(self.epoch_times[-10:])
        remaining = (self.total_epochs - epoch) * avg_time
        eta_str = str(timedelta(seconds=int(remaining)))

        # Improvement marker
        marker = " ★ BEST" if improved else ""

        # Clear the batch progress line
        sys.stdout.write("\r" + " " * 100 + "\r")

        # Epoch header line
        print(f"  Epoch {epoch:>4d}/{self.total_epochs} │ "
              f"train={train_metrics.get('total', 0):.6f} │ "
              f"val={val_metrics.get('total', 0):.6f} │ "
              f"lr={lr:.2e} │ {elapsed:.1f}s │ ETA: {eta_str}{marker}")

        # Detailed loss breakdown (every 5 epochs or at start/end)
        if epoch == 1 or epoch % 5 == 0 or epoch == self.total_epochs or improved:
            self._print_loss_breakdown(train_metrics, val_metrics)

    def _print_loss_breakdown(
        self, train_m: Dict[str, float], val_m: Dict[str, float],
    ):
        """Print detailed per-loss breakdown table."""
        keys = [k for k in self.LOSS_ORDER if k in train_m or k in val_m]
        if not keys:
            return

        print(f"  {'─' * 68}")
        print(f"  {'Loss':>20s} │ {'Train':>14s} │ {'Val':>14s} │ {'Ratio':>8s}")
        print(f"  {'─' * 68}")
        for k in keys:
            tv = train_m.get(k, 0.0)
            vv = val_m.get(k, 0.0)
            ratio = vv / max(tv, 1e-15)
            bar = "◆" if k == "total" else " "
            print(f"  {bar}{k:>19s} │ {tv:>14.6e} │ {vv:>14.6e} │ {ratio:>8.2f}")
        print(f"  {'─' * 68}")

    def stage_complete(self, best_loss: float):
        elapsed = time.time() - self.stage_start
        name = self.STAGE_NAMES.get(self.stage, f"Stage {self.stage}")
        print(f"\n  ✓ {name} complete in {str(timedelta(seconds=int(elapsed)))}")
        print(f"    Best validation loss: {best_loss:.6f}")
        print(f"{'═' * 78}\n")


# ═══════════════════════════════════════════════════════════════════════
#  Core Training Functions
# ═══════════════════════════════════════════════════════════════════════

def get_device(config: dict) -> torch.device:
    dev = config.get("device", "auto")
    mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if dev == "mps" and mps_ok:
        return torch.device("mps")
    if dev == "mps" and not mps_ok:
        print("  [WARN] MPS requested but not available, falling back to CPU")
        return torch.device("cpu")
    if dev == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if mps_ok:
            return torch.device("mps")
        return torch.device("cpu")
    if dev == "cpu":
        return torch.device("cpu")
    if dev == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device(dev)


def build_scheduler(optimizer, cfg: dict, steps_per_epoch: int):
    sched_type = cfg.get("scheduler", "cosine")
    warmup_epochs = cfg.get("warmup_epochs", 10)
    total_epochs = cfg.get("epochs", 200)
    warmup_epochs = min(warmup_epochs, total_epochs)
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch

    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=max(warmup_steps, 1))
    cosine = CosineAnnealingLR(optimizer, T_max=max(total_steps - warmup_steps, 1))
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])


class AdaptiveLRController:
    """Tracks val metric history and auto-adjusts LR: increase when improving, decrease when stalled.

    Strategy:
      - After warmup, if val metric improves for `grow_patience` consecutive epochs,
        try boosting LR by `grow_factor` (up to `max_lr`).
      - If val metric stagnates for `shrink_patience` epochs, reduce LR by `shrink_factor`.
      - Cooldown period after each adjustment prevents oscillation.
      - Tracks the best LR that produced improvement for warm-restart reference.
    """

    def __init__(self, optimizer, cfg: dict, warmup_epochs: int = 5):
        self.optimizer = optimizer
        self.enabled = bool(cfg.get("enable", True))
        self.warmup_epochs = warmup_epochs
        self.max_lr = float(cfg.get("max_lr", 1e-3))
        self.min_lr = float(cfg.get("min_lr", 1e-6))
        self.shrink_patience = int(cfg.get("shrink_patience", 4))
        self.shrink_factor = float(cfg.get("shrink_factor", 0.6))
        self.grow_patience = int(cfg.get("grow_patience", 3))
        self.grow_factor = float(cfg.get("grow_factor", 1.3))
        self.cooldown = int(cfg.get("cooldown", 3))
        self.min_delta = float(cfg.get("min_delta", 1e-4))

        self.best_metric = float("inf")
        self.best_lr = float(optimizer.param_groups[0]["lr"])
        self.no_improve_count = 0
        self.improve_count = 0
        self.cooldown_left = 0
        self.adjustments = []

    def get_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def _set_lr(self, new_lr: float):
        new_lr = max(self.min_lr, min(self.max_lr, new_lr))
        for g in self.optimizer.param_groups:
            g["lr"] = new_lr

    def step(self, epoch: int, metric: float, scheduler=None) -> str:
        """Call after validation each epoch. Returns action string for logging."""
        if not self.enabled:
            return ""
        if epoch <= self.warmup_epochs:
            if metric < self.best_metric - self.min_delta:
                self.best_metric = metric
                self.best_lr = self.get_lr()
            return ""

        action = ""
        old_lr = self.get_lr()

        if metric < self.best_metric - self.min_delta:
            self.best_metric = metric
            self.best_lr = old_lr
            self.improve_count += 1
            self.no_improve_count = 0

            if self.cooldown_left <= 0 and self.improve_count >= self.grow_patience:
                new_lr = min(self.max_lr, old_lr * self.grow_factor)
                if new_lr > old_lr + 1e-12:
                    self._set_lr(new_lr)
                    if scheduler is not None:
                        _scale_scheduler_base_lrs(scheduler, new_lr / max(old_lr, 1e-12), self.max_lr)
                    action = f"GROW lr {old_lr:.3e}->{new_lr:.3e} (improved {self.improve_count} eps)"
                    self.cooldown_left = self.cooldown
                    self.improve_count = 0
        else:
            self.no_improve_count += 1
            self.improve_count = 0

            if self.cooldown_left > 0:
                self.cooldown_left -= 1
            elif self.no_improve_count >= self.shrink_patience:
                new_lr = max(self.min_lr, old_lr * self.shrink_factor)
                if new_lr < old_lr - 1e-12:
                    self._set_lr(new_lr)
                    if scheduler is not None:
                        _scale_scheduler_base_lrs(scheduler, new_lr / max(old_lr, 1e-12), self.max_lr)
                    action = f"SHRINK lr {old_lr:.3e}->{new_lr:.3e} (stalled {self.no_improve_count} eps)"
                    self.cooldown_left = self.cooldown
                    self.no_improve_count = 0

        if self.cooldown_left > 0 and not action:
            self.cooldown_left -= 1

        if action:
            self.adjustments.append((epoch, action))
        return action


def _scale_scheduler_base_lrs(scheduler, factor: float, max_lr: float = float("inf")):
    """Scale scheduler base_lrs recursively; cap at max_lr to prevent unbounded growth."""
    if scheduler is None:
        return
    if hasattr(scheduler, "base_lrs"):
        scheduler.base_lrs = [
            max(0.0, min(max_lr, float(lr) * float(factor)))
            for lr in scheduler.base_lrs
        ]
    if hasattr(scheduler, "_schedulers"):
        for sch in scheduler._schedulers:
            _scale_scheduler_base_lrs(sch, factor, max_lr)


def _to_float_dict(d: dict) -> dict:
    out = {}
    for k, v in (d or {}).items():
        if v is None:
            continue
        out[k] = float(v) if not isinstance(v, (int, float)) else float(v)
    return out


class ExponentialMovingAverage:
    """EMA for model parameters (no architecture change)."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(min(max(decay, 0.0), 0.99999))
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.detach().clone()

    def update(self, model: nn.Module):
        one_minus = 1.0 - self.decay
        for name, p in model.named_parameters():
            if not p.requires_grad or name not in self.shadow:
                continue
            self.shadow[name].mul_(self.decay).add_(p.detach(), alpha=one_minus)

    def store(self, model: nn.Module):
        self.backup = {}
        for name, p in model.named_parameters():
            if p.requires_grad and name in self.shadow:
                self.backup[name] = p.detach().clone()

    def copy_to(self, model: nn.Module):
        for name, p in model.named_parameters():
            if p.requires_grad and name in self.shadow:
                p.data.copy_(self.shadow[name].data)

    def restore(self, model: nn.Module):
        for name, p in model.named_parameters():
            if p.requires_grad and name in self.backup:
                p.data.copy_(self.backup[name].data)
        self.backup = {}

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state_dict: Optional[Dict[str, torch.Tensor]]):
        if not state_dict:
            return
        for k, v in state_dict.items():
            if k in self.shadow:
                self.shadow[k] = v.detach().clone()

    def model_state_dict(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        state = deepcopy(model.state_dict())
        for name, v in self.shadow.items():
            if name in state:
                state[name] = v.detach().clone()
        return state


def build_stage_weights(base: dict, overrides: dict) -> dict:
    """
    base: model.loss_weights (or config loss defaults)
    overrides: training.stageX.loss_overrides
    """
    w = deepcopy(base)
    w = _to_float_dict(w)
    w.setdefault("data_T", w.get("data", 1.0))
    w.setdefault("data_eps", w.get("data", 1.0))

    ov = _to_float_dict(overrides)
    w.update(ov)
    return w


def physics_ramp_scale(epoch_idx: int, ramp_cfg: dict) -> float:
    if not ramp_cfg or not ramp_cfg.get("enable", False):
        return 1.0
    warm = int(ramp_cfg.get("warmup_epochs", 0))
    ramp = int(ramp_cfg.get("ramp_epochs", 0))
    s0 = float(ramp_cfg.get("start_scale", 1.0))
    s1 = float(ramp_cfg.get("end_scale", 1.0))

    if epoch_idx < warm:
        return s0
    if ramp <= 0:
        return s1

    t = (epoch_idx - warm) / float(ramp)  # 0 -> 1
    t = max(0.0, min(1.0, t))
    return s0 + (s1 - s0) * t


def apply_physics_ramp(weights: dict, scale: float) -> dict:
    w = deepcopy(weights)
    for k in PHYSICS_KEYS:
        if k in w:
            w[k] = float(w[k]) * float(scale)
    return w


def apply_stage3_temperature_focus(weights: dict, epoch_idx: int, stage_cfg: dict) -> tuple:
    """
    Stage3 late-phase temperature-focused reweighting.
    Keep physics early, then gradually increase data_T emphasis.
    """
    w = deepcopy(weights)
    cfg = (stage_cfg or {}).get("temperature_focus_schedule", {}) or {}
    if not bool(cfg.get("enable", False)):
        return w, 1.0

    start_epoch = int(cfg.get("start_epoch", 7))
    ramp_epochs = int(cfg.get("ramp_epochs", 12))
    mul_start = float(cfg.get("data_T_mul_start", 1.0))
    mul_end = float(cfg.get("data_T_mul_end", 2.2))

    if epoch_idx < start_epoch:
        mul = mul_start
    elif ramp_epochs <= 0:
        mul = mul_end
    else:
        t = (epoch_idx - start_epoch) / float(ramp_epochs)
        t = max(0.0, min(1.0, t))
        mul = mul_start + (mul_end - mul_start) * t

    if "data_T" in w:
        w["data_T"] = float(w["data_T"]) * float(mul)
    return w, float(mul)


def stage_teacher_forcing(stage_cfg: dict) -> tuple:
    tf = stage_cfg.get("teacher_forcing", {}) or {}
    use_gt_eps = bool(tf.get("use_gt_epsilon_for_fbg", False))
    use_gt_T = bool(tf.get("use_gt_T_for_fbg", False))
    return use_gt_eps, use_gt_T, 0.0


def stage_teacher_forcing_for_epoch(stage_cfg: dict, epoch: int) -> tuple:
    """Teacher-forcing schedule with gradual blend.
    Returns (use_gt_eps, use_gt_T, alpha) where alpha fades from 1→0."""
    base = stage_teacher_forcing(stage_cfg)
    sched = stage_cfg.get("teacher_forcing_schedule", {}) or {}
    if not bool(sched.get("enable", False)):
        return base
    warm_epochs = int(sched.get("warmup_epochs", 0))
    ramp_epochs = int(sched.get("ramp_epochs", 4))
    if epoch <= warm_epochs:
        use_gt_eps = bool(sched.get("warmup_use_gt_epsilon_for_fbg", True))
        use_gt_T = bool(sched.get("warmup_use_gt_T_for_fbg", True))
        return use_gt_eps, use_gt_T, 1.0
    fade_epoch = epoch - warm_epochs
    if fade_epoch <= ramp_epochs:
        alpha = 1.0 - fade_epoch / ramp_epochs
        use_gt_eps = bool(sched.get("warmup_use_gt_epsilon_for_fbg", True))
        use_gt_T = bool(sched.get("warmup_use_gt_T_for_fbg", True))
        return use_gt_eps, use_gt_T, max(0.0, alpha)
    return base[0], base[1], 0.0


def stage_monitor_name(stage: int, stage_cfg: Optional[dict] = None) -> str:
    """Return monitor name by stage; Stage3 can use config-driven monitor."""
    stage_cfg = stage_cfg or {}
    if stage == 1:
        return "mae_T_val"
    if stage == 2:
        return "mae_eps_val"
    return str(stage_cfg.get("monitor_name", "stage3_composite"))


def print_effective_stage_settings(stage: int, epoch: int, w: dict, tf: tuple, scale: float):
    keys = ["data_T", "data_eps", "fbg", "pde", "energy", "rate", "smooth", "soc_feasibility", "yield_strain", "tikhonov"]
    msg = {k: float(w.get(k, 0.0)) for k in keys}
    alpha = tf[2] if len(tf) >= 3 else 0.0
    print(f"  [Stage {stage} | Epoch {epoch}] physics_scale={scale:.3f} teacher_forcing=(gt_eps={tf[0]}, gt_T={tf[1]}, alpha={alpha:.2f})")
    print(f"    weights: {msg}")


def train_one_epoch(
    model: DynOpticRWKV,
    loader,
    optimizer,
    scheduler,
    device: torch.device,
    stage: int,
    grad_clip: float = 1.0,
    dashboard: Optional[TrainingDashboard] = None,
    max_validate_batches: Optional[int] = None,
    max_train_batches_per_epoch: Optional[int] = None,
    ema: Optional[ExponentialMovingAverage] = None,
    max_lr: float = float("inf"),
) -> Dict[str, float]:
    model.train()
    if hasattr(loader.dataset, "set_augment"):
        loader.dataset.set_augment(True)

    n_batches = 0
    last_loss = 0.0
    total_train_batches = max_train_batches_per_epoch if max_train_batches_per_epoch else len(loader)

    for batch_idx, batch in enumerate(loader):
        if max_train_batches_per_epoch is not None and n_batches >= max_train_batches_per_epoch:
            break
        dl = batch["delta_lambda"].to(device)
        T_true = batch["T_true"].to(device)
        eps_true = batch["epsilon_true"].to(device)
        Q = batch["Q"].to(device)
        I_current = batch["current"].to(device)

        losses = model.training_step(
            dl, T_true, eps_true, Q, I_current, stage=stage,
        )

        # Batch 0 debug: verify weights are in effect
        if batch_idx == 0:
            print("  [DEBUG training_step return] fbg_weighted/energy_weighted =",
                  losses.get("fbg_weighted"), losses.get("energy_weighted"))

        loss = losses["total"]
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Loss is not finite at batch {batch_idx}: "
                f"total={loss.item():.6f}, "
                f"data_T={losses.get('data_T', torch.tensor(float('nan'))).item():.4f}, "
                f"pde={losses.get('pde', torch.tensor(float('nan'))).item():.4e}, "
                f"energy={losses.get('energy', torch.tensor(float('nan'))).item():.4e}, "
                f"fbg={losses.get('fbg_chi2_mean', torch.tensor(float('nan'))).item():.4f}"
            )
        optimizer.zero_grad()
        loss.backward()

        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()
        scheduler.step()
        # Hard-cap: scheduler base_lrs may drift above max_lr; enforce after every step
        if math.isfinite(max_lr):
            for _g in optimizer.param_groups:
                if _g["lr"] > max_lr:
                    _g["lr"] = max_lr
        if ema is not None:
            ema.update(model)

        last_loss = loss.item()
        n_batches += 1

        if dashboard is not None:
            dashboard.batch_progress(batch_idx, last_loss)

        # Heartbeat every 50 batches so we can distinguish training hang vs validate hang
        if batch_idx % 50 == 0 and batch_idx > 0:
            shown_batch = min(batch_idx + 1, total_train_batches)
            sys.stdout.write(f"\r  [train] batch {shown_batch}/{total_train_batches}  loss={last_loss:.4f}   ")
            sys.stdout.flush()

        # Prevent MPS command-queue accumulation on Apple Silicon
        if device.type == "mps" and batch_idx % 200 == 0 and batch_idx > 0:
            torch.mps.synchronize()

    # Compute clean train metrics (no augmentation, eval mode)
    # so that train_loss and val_loss are directly comparable.
    if hasattr(loader.dataset, "set_augment"):
        loader.dataset.set_augment(False)
    sys.stdout.write("\n")  # newline after heartbeat line
    # Free accumulated MPS state before the (expensive) full-set validate pass
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    m = validate(model, loader, device, stage, max_batches=max_validate_batches, loader_name="train",
                  show_progress=True, compute_mae=True)
    return m


def _progress_bar(desc: str, current: int, total: int, extra: str = ""):
    """Single-line progress bar (same style as batch_progress)."""
    total = max(total, 1)
    pct = min(1.0, current / total)
    bar_len = 24
    filled = int(bar_len * pct)
    bar = '█' * filled + '░' * (bar_len - filled)
    sys.stdout.write(f"\r  [{desc:14s}] |{bar}| {100*pct:5.1f}% {extra}".ljust(70))
    sys.stdout.flush()


@torch.no_grad()
def validate(
    model: DynOpticRWKV,
    loader,
    device: torch.device,
    stage: int,
    max_batches: Optional[int] = None,
    loader_name: str = "val",
    show_progress: bool = False,
    compute_mae: bool = False,
) -> Dict[str, float]:
    """Validate on loader. If compute_mae, also computes MAE in same pass (no extra forward)."""
    if len(loader) == 0:
        return {} if not compute_mae else {"mae_T": 0.0, "mae_eps": 0.0}

    model.eval()
    accum = {}
    sum_mae_T = 0.0
    sum_mae_eps = 0.0
    n_mae = 0
    n_batches = 0
    total_batches = min(len(loader), max_batches) if max_batches else len(loader)

    for batch in loader:
        if max_batches is not None and n_batches >= max_batches:
            break
        try:
            dl = batch["delta_lambda"].to(device)
            T_true = batch["T_true"].to(device)
            eps_true = batch["epsilon_true"].to(device)
            Q = batch["Q"].to(device)
            I_current = batch["current"].to(device)

            losses = model.training_step(
                dl, T_true, eps_true, Q, I_current, stage=stage,
            )

            for k, v in losses.items():
                if isinstance(v, torch.Tensor) and v.dim() == 0:
                    accum[k] = accum.get(k, 0.0) + v.item()
            n_batches += 1

            if compute_mae and "T_hat" in losses and "epsilon_hat" in losses:
                T_hat = losses["T_hat"]
                eps_hat = losses["epsilon_hat"]
                if model.norm_stats and "T_true" in model.norm_stats and "epsilon_true" in model.norm_stats:
                    mean_T, std_T = model.norm_stats["T_true"]
                    mean_eps, std_eps = model.norm_stats["epsilon_true"]
                    T_hat_p = T_hat * std_T + mean_T
                    T_true_p = T_true * std_T + mean_T
                    eps_hat_p = eps_hat * std_eps + mean_eps
                    eps_true_p = eps_true * std_eps + mean_eps
                else:
                    T_hat_p, T_true_p = T_hat, T_true
                    eps_hat_p, eps_true_p = eps_hat, eps_true
                mae_T = (T_hat_p - T_true_p).abs().mean().item()
                mae_eps = (eps_hat_p - eps_true_p).abs().mean().item()
                if mae_T == mae_T and mae_eps == mae_eps:
                    sum_mae_T += mae_T
                    sum_mae_eps += mae_eps
                    n_mae += 1

            if show_progress and (n_batches % 8 == 0 or n_batches >= total_batches):
                total_loss = accum.get("total", 0.0) / n_batches
                extra = f"loss={total_loss:.4f}"
                if compute_mae and n_mae > 0:
                    extra += f" T={sum_mae_T/n_mae:.3f} ε={sum_mae_eps/n_mae:.2e}"
                _progress_bar(f"validate {loader_name}", n_batches, total_batches, extra)

            # Prevent MPS command-queue buildup on long validate passes
            if device.type == "mps" and n_batches % 100 == 0 and n_batches > 0:
                torch.mps.synchronize()
                torch.mps.empty_cache()

        except Exception as e:
            sys.stdout.write("\n")
            raise RuntimeError(f"validate batch {n_batches} failed: {e}") from e

    if show_progress:
        sys.stdout.write("\n")
    result = {k: v / max(n_batches, 1) for k, v in accum.items()}
    if compute_mae and n_mae > 0:
        result["mae_T"] = sum_mae_T / n_mae
        result["mae_eps"] = sum_mae_eps / n_mae
    # #region agent log
    _dbg("validate exit", {"loader_name": loader_name, "n_batches_used": n_batches, "total": result.get("total"), "loader_len": len(loader)}, "H2")
    # #endregion agent log
    return result


@torch.no_grad()
def compute_mae(
    model: DynOpticRWKV,
    loader,
    device: torch.device,
    max_batches: Optional[int] = None,
    show_progress: bool = False,
    desc: str = "MAE",
) -> Dict[str, float]:
    """Compute MAE for T and epsilon on a loader. If max_batches is set, limit (faster on large train set)."""
    if len(loader) == 0:
        return {"mae_T": 0.0, "mae_eps": 0.0}

    model.eval()
    sum_mae_T = 0.0
    sum_mae_eps = 0.0
    n = 0
    total_batches = min(len(loader), max_batches) if max_batches else len(loader)

    for batch in loader:
        if max_batches is not None and n >= max_batches:
            break
        try:
            dl = batch["delta_lambda"].to(device)
            T_true = batch["T_true"].to(device)
            eps_true = batch["epsilon_true"].to(device)

            out = model(dl)
            T_hat = out["T_hat"]
            eps_hat = out["epsilon_hat"]

            # Denorm before MAE when norm_stats exists (MAE in physical units)
            if model.norm_stats and "T_true" in model.norm_stats and "epsilon_true" in model.norm_stats:
                mean_T, std_T = model.norm_stats["T_true"]
                mean_eps, std_eps = model.norm_stats["epsilon_true"]
                T_hat_p = T_hat * std_T + mean_T
                T_true_p = T_true * std_T + mean_T
                eps_hat_p = eps_hat * std_eps + mean_eps
                eps_true_p = eps_true * std_eps + mean_eps
            else:
                T_hat_p, T_true_p = T_hat, T_true
                eps_hat_p, eps_true_p = eps_hat, eps_true
            mae_T = (T_hat_p - T_true_p).abs().mean().item()
            mae_eps = (eps_hat_p - eps_true_p).abs().mean().item()
            if mae_T != mae_T or mae_eps != mae_eps:
                raise ValueError("MAE produced NaN")
            sum_mae_T += mae_T
            sum_mae_eps += mae_eps
            n += 1

            if show_progress and (n % 8 == 0 or n >= total_batches):
                _progress_bar(desc, n, total_batches, f"T={sum_mae_T/n:.4f} ε={sum_mae_eps/n:.2e}")
        except Exception as e:
            if show_progress:
                sys.stdout.write("\n")
            raise RuntimeError(f"compute_mae batch {n} failed: {e}") from e

    if show_progress:
        sys.stdout.write("\n")
    if n == 0:
        return {"mae_T": 0.0, "mae_eps": 0.0}
    return {
        "mae_T": sum_mae_T / n,
        "mae_eps": sum_mae_eps / n,
    }


@torch.no_grad()
def _physics_audit(model: DynOpticRWKV, train_loader, device: torch.device, stage: int = 1):
    """Physics audit using a real batch from dataloader (same denorm + σ_rel as training).
    Produces interpretable numbers (e.g. fbg ~ 1e-2, pde ~ 1e-2).
    """
    model.eval()
    batch = next(iter(train_loader))
    dl = batch["delta_lambda"].to(device)
    T_true = batch["T_true"].to(device)
    eps_true = batch["epsilon_true"].to(device)
    Q = batch["Q"].to(device)
    I_current = batch["current"].to(device)
    losses = model.training_step(dl, T_true, eps_true, Q, I_current, stage=stage)
    # Unit check + FBG decomposition audit (diagnose χ² blow-up root cause)
    if model.norm_stats:
        mean_dl, std_dl = model.norm_stats["delta_lambda"]
        mean_T, std_T = model.norm_stats["T_true"]
        mean_eps, std_eps = model.norm_stats["epsilon_true"]
        dl_phys = dl * std_dl + mean_dl
        T_phys = T_true * std_T + mean_T
        eps_phys = eps_true * std_eps + mean_eps
    else:
        dl_phys, T_phys, eps_phys = dl, T_true, eps_true
    lamB = model.fbg.lambda_B.to(device)
    K_eps = model.fbg.K_epsilon.to(device)
    K_T = model.fbg.K_T.to(device)
    sigma_rel = model.physics_loss.sigma_rel.to(device).to(dl_phys.dtype)
    relative_shift = (dl_phys / lamB).abs().mean().item()
    K_eps_eps = (K_eps * eps_phys).abs().mean().item()
    K_T_T = (K_T * T_phys).abs().mean().item()
    pred = K_eps * eps_phys + K_T * T_phys
    residual = (dl_phys / lamB) - pred
    res_mean = residual.abs().mean().item()
    whitened_mean = (residual.abs() / sigma_rel).mean().item()
    print(f"  [FBG decomposition GT] mean(|Δλ/λ|)={relative_shift:.2e}, mean(|K_eps·ε|)={K_eps_eps:.2e}, "
          f"mean(|K_T·ΔT|)={K_T_T:.2e}")
    # T definition sanity: if mean(|ΔT-T_amb|)~298 then T was treated as absolute (bug)
    T_amb = model.physics_loss.T_ambient
    if model.norm_stats:
        print(f"  [T definition] norm_stats T_true mean={mean_T:.2f} (expect ~0-20 for ΔT; ~298 if absolute)")
    mean_abs_dT = T_phys.abs().mean().item()
    mean_abs_dT_minus_amb = (T_phys - T_amb).abs().mean().item()
    print(f"  [T definition] mean(|ΔT|)={mean_abs_dT:.2e}, mean(|ΔT−T_amb|)={mean_abs_dT_minus_amb:.2e} "
          f"(T_amb={T_amb:.1f}; if ~298 then ΔT was wrongly treated as T_abs)")
    print(f"  [FBG data-consistency] mean(|residual|)={res_mean:.2e}, mean(|residual/σ_rel|)={whitened_mean:.2e} "
          f"(σ_rel={sigma_rel.item():.2e})")
    # Model-consistency: use T_hat, eps_hat to diagnose if model has learned FBG alignment
    T_hat_out = losses.get("T_hat")
    eps_hat_out = losses.get("epsilon_hat")
    if not model.norm_stats:
        print(f"  [FBG model-consistency] skipped: norm_stats not set")
    elif T_hat_out is not None and eps_hat_out is not None:
        T_hat_phys = T_hat_out * std_T + mean_T
        eps_hat_phys = eps_hat_out * std_eps + mean_eps
        pred_model = K_eps * eps_hat_phys + K_T * T_hat_phys
        residual_model = (dl_phys / lamB) - pred_model
        whitened_mean_model = (residual_model.abs() / sigma_rel).mean().item()
        print(f"  [FBG model-consistency] mean(|residual_model/σ_rel|)={whitened_mean_model:.2e} (target ~1)")
    dl_mean = dl_phys.abs().mean().item()
    print(f"  [unit check] Δλ_phys mean(|·|)={dl_mean:.2e} m (expect ~1e-9–1e-6 if nm-scale; ~1e-12 if pm)")
    fbg_chi2 = losses.get("fbg_chi2_mean", torch.tensor(float("nan"), device=device)).item()
    fbg_weighted = losses.get("fbg_weighted", torch.tensor(float("nan"), device=device)).item()
    pde = losses.get("pde", torch.tensor(float("nan"), device=device)).item()
    energy = losses.get("energy", torch.tensor(float("nan"), device=device)).item()
    pde_raw = losses.get("pde_raw", torch.tensor(float("nan"), device=device)).item()
    energy_raw = losses.get("energy_raw", torch.tensor(float("nan"), device=device)).item()
    print("  ✓ Physics audit (real batch, same denorm+σ_rel as training): "
          f"fbg_chi2={fbg_chi2:.4f} (target 0.5–2), fbg_weighted={fbg_weighted:.2e}")
    print(f"    pde={pde:.2e} (raw={pde_raw:.2e}), energy={energy:.2e} (raw={energy_raw:.2e})")


def data_sanity_check(samples: List[Dict], train_ds, val_ds, test_ds, config: Optional[dict] = None) -> bool:
    """Validate data quality before training. Returns True if OK."""
    errors = []

    if len(samples) < 3:
        errors.append(f"Too few samples: {len(samples)}, need >= 3 for train/val/test split")

    for i, s in enumerate(samples):
        for key in ["delta_lambda", "T_true", "epsilon_true", "Q", "current"]:
            if key not in s:
                errors.append(f"Sample {i} missing key '{key}'")
                continue
            t = s[key]
            if isinstance(t, torch.Tensor):
                if t.isnan().any() or t.isinf().any():
                    errors.append(f"Sample {i} key '{key}' has NaN/Inf")
                if t.numel() < 10:
                    errors.append(f"Sample {i} key '{key}' has too few points: {t.numel()}")

    # Check T, eps ranges (physical sanity)
    all_T = torch.cat([s["T_true"] for s in samples], dim=0)
    all_eps = torch.cat([s["epsilon_true"] for s in samples], dim=0)
    data_cfg = (config or {}).get("data", {}) if isinstance(config, dict) else {}
    temp_repr = str(data_cfg.get("temperature_representation", "deltaT")).lower()
    if temp_repr in ("absolute", "absolutet"):
        if all_T.min() < 200 or all_T.max() > 450:
            errors.append(
                f"Absolute T range [{all_T.min():.1f}, {all_T.max():.1f}] K outside [200, 450]"
            )
    else:
        if all_T.min() < -50 or all_T.max() > 200:
            errors.append(
                f"ΔT range [{all_T.min():.1f}, {all_T.max():.1f}] K (relative to ambient) outside [-50, 200]"
            )
    if all_eps.abs().max() > 0.1:
        errors.append(f"|eps| max {all_eps.abs().max():.2e} > 0.1 (likely unnormalized)")

    # Check val has samples
    if len(val_ds) == 0:
        errors.append("Validation set has 0 windows")

    if errors:
        print("\n  ⚠ DATA SANITY CHECK FAILED:")
        for e in errors:
            print(f"    - {e}")
        return False

    print("\n  ✓ Data sanity check passed")
    if temp_repr in ("absolute", "absolutet"):
        print(f"    T_abs range: [{all_T.min():.2f}, {all_T.max():.2f}] K")
    else:
        print(f"    ΔT range: [{all_T.min():.2f}, {all_T.max():.2f}] K (relative to ambient)")
    print(f"    ε range: [{all_eps.min():.2e}, {all_eps.max():.2e}]")
    return True


def _to_np(v):
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().numpy()
    if isinstance(v, np.ndarray):
        return v
    return np.asarray(v)


def _safe_name(x: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(x)).strip("_") or "sample"


def save_training_data_bundle(samples: List[Dict], config: dict) -> Path:
    """
    Save generated/loaded samples into a timestamped bundle under data/.
    Includes per-run NPZ files and a JSON manifest for traceability.
    """
    data_cfg = config.get("data", {}) or {}
    archive_cfg = data_cfg.get("archive", {}) or {}
    prefix = str(archive_cfg.get("prefix", "trained_data"))
    root_dir = Path(str(archive_cfg.get("root_dir", "./data")))
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    bundle_dir = root_dir / f"{prefix}-{timestamp}"
    bundle_dir.mkdir(parents=True, exist_ok=False)

    manifest = {
        "created_at": datetime.now().isoformat(),
        "bundle_dir": str(bundle_dir),
        "source": str(data_cfg.get("source", "synthetic")),
        "num_samples": len(samples),
        "files": [],
    }

    for i, s in enumerate(samples):
        run_id = _safe_name(s.get("run_id", f"sample_{i:04d}"))
        cycle_name = str(s.get("cycle_name", "unknown"))
        out_file = bundle_dir / f"{i:04d}_{run_id}.npz"

        payload = {}
        for k, v in s.items():
            if isinstance(v, (torch.Tensor, np.ndarray, list, tuple)):
                try:
                    payload[k] = _to_np(v)
                except Exception:
                    # Skip non-array-like values that cannot be serialized.
                    continue
            elif isinstance(v, (int, float, str, bool)):
                payload[k] = np.array(v)
            else:
                # Skip unsupported objects.
                continue

        np.savez(out_file, **payload)
        length = None
        if "delta_lambda" in payload:
            arr = np.asarray(payload["delta_lambda"])
            length = int(arr.shape[0]) if arr.ndim >= 1 else None
        manifest["files"].append(
            {
                "index": i,
                "run_id": run_id,
                "cycle_name": cycle_name,
                "path": str(out_file),
                "length": length,
            }
        )

    with open(bundle_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"  ✓ Training data bundle saved: {bundle_dir}")
    return bundle_dir


def plot_training_curves(history: TrainingHistory, log_dir: Path):
    """Save training curves (train/val loss, MAE) to log_dir/training_curves.png.
    Uses global_epoch for x-axis (continuous timeline across stages).
    """
    if not HAS_MATPLOTLIB or not history.records:
        return

    stages = sorted(set(r["stage"] for r in history.records))
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for stage in stages:
        recs = [r for r in history.records if r["stage"] == stage]
        # Use global_epoch for continuous x-axis; fallback to 1-based index in full record list
        epochs = [r.get("global_epoch", history.records.index(r) + 1) for r in recs]

        ax = axes[0, 0]
        train_loss = [r.get("train_total", r.get("total", 0)) for r in recs]
        val_loss = [r.get("val_total", r.get("val_loss", 0)) for r in recs]
        if any(train_loss):
            ax.plot(epochs, train_loss, label=f"Stage {stage} Train", marker=".", markersize=3)
        if any(val_loss):
            ax.plot(epochs, val_loss, label=f"Stage {stage} Val", marker=".", markersize=3)

        ax = axes[0, 1]
        mae_T_tr = [r.get("mae_T_train", 0) for r in recs]
        mae_T_val = [r.get("mae_T_val", 0) for r in recs]
        if any(mae_T_tr) or any(mae_T_val):
            ax.plot(epochs, mae_T_tr, label=f"Stage {stage} MAE_T (train)", marker=".", markersize=3)
            ax.plot(epochs, mae_T_val, label=f"Stage {stage} MAE_T (val)", marker=".", markersize=3)

        ax = axes[1, 0]
        mae_eps_tr = [r.get("mae_eps_train", 0) for r in recs]
        mae_eps_val = [r.get("mae_eps_val", 0) for r in recs]
        if any(mae_eps_tr) or any(mae_eps_val):
            ax.plot(epochs, mae_eps_tr, label=f"Stage {stage} MAE_ε (train)", marker=".", markersize=3)
            ax.plot(epochs, mae_eps_val, label=f"Stage {stage} MAE_ε (val)", marker=".", markersize=3)

    axes[0, 0].set_title("Total Loss")
    axes[0, 0].set_xlabel("Global Epoch")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_title("MAE (Temperature)")
    axes[0, 1].set_xlabel("Global Epoch")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].set_title("MAE (Strain)")
    axes[1, 0].set_xlabel("Global Epoch")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Per-stage loss summary
    ax = axes[1, 1]
    ax.axis("off")
    summary_lines = []
    for stage in stages:
        recs = [r for r in history.records if r["stage"] == stage]
        if not recs:
            continue
        last = recs[-1]
        v = last.get("val_total", last.get("best_val", 0))
        vt = last.get("mae_T_val", 0)
        ve = last.get("mae_eps_val", 0)
        summary_lines.append(
            f"Stage {stage}: val_loss={v:.6f} @ epoch {last['epoch']}\n"
            f"  MAE_T_val={vt:.6f}, MAE_ε_val={ve:.6e}"
        )
    ax.text(0.1, 0.9, "Training Summary\n" + "\n".join(summary_lines), fontsize=10, family="monospace")

    plt.tight_layout()
    out_path = log_dir / "training_curves.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\n  Training curves saved to {out_path}")


def train_stage(
    model: DynOpticRWKV,
    train_loader,
    val_loader,
    stage: int,
    stage_cfg: dict,
    config: dict,
    device: torch.device,
    checkpoint_dir: Path,
    history: Optional[TrainingHistory] = None,
    resume_state: Optional[dict] = None,
):
    model.set_stage(stage)

    assert len(train_loader) > 0, "Train loader is empty"
    real_steps_per_epoch = max(1, len(train_loader))

    tf_flags = stage_teacher_forcing_for_epoch(stage_cfg, epoch=1)
    model.set_teacher_forcing(*tf_flags)

    loss_cfg = config.get("loss", {})
    training_cfg = config.get("training", {})

    base_w = dict(model.loss_weights)
    base_w.setdefault("smooth", float(loss_cfg.get("lambda_smoothness", 0.001)))
    stage_w = build_stage_weights(base_w, stage_cfg.get("loss_overrides", {}))

    print("  [DEBUG stage override] loss_overrides =", stage_cfg.get("loss_overrides"))
    print("  [DEBUG stage override] base_w energy/fbg =", base_w.get("energy"), base_w.get("fbg"))
    print("  [DEBUG stage override] stage_w energy/fbg =", stage_w.get("energy"), stage_w.get("fbg"))

    if stage == 2:
        assert stage_w.get("pde", 0.0) == 0.0 and stage_w.get("energy", 0.0) == 0.0, (
            "Stage2 must set pde=0 and energy=0 when thermal is frozen."
        )
        data_t_w = float(stage_w.get("data_T", 0.0))
        if data_t_w > 0.0:
            print(
                f"  [INFO] Stage2 uses data_T={data_t_w:.4f} to anchor thermal branch "
                f"and reduce temperature drift."
            )

    ramp_cfg = stage_cfg.get("physics_ramp", {})

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    base_epochs = int(stage_cfg.get("epochs", 200))

    virtual_cfg = training_cfg.get("virtual_epoch", {}) or {}
    v_enabled = bool(virtual_cfg.get("enabled", False))
    v_steps = int(virtual_cfg.get("steps_per_epoch", 280))
    v_steps = max(1, min(v_steps, real_steps_per_epoch))
    step_budget_multiplier = float(virtual_cfg.get("step_budget_multiplier", 1.0))
    step_budget_multiplier = max(0.1, step_budget_multiplier)

    if v_enabled:
        epochs = int(math.ceil((base_epochs * real_steps_per_epoch / v_steps) * step_budget_multiplier))
        steps_per_epoch = v_steps
    else:
        epochs = base_epochs
        steps_per_epoch = real_steps_per_epoch

    dashboard = TrainingDashboard(stage, epochs, len(train_loader))
    dashboard.total_batches = steps_per_epoch
    dashboard.stage_header(trainable, total)
    if v_enabled:
        print(
            f"  [Virtual Epoch] enabled: {steps_per_epoch} train steps/epoch "
            f"(real loader steps={real_steps_per_epoch}), epoch_count={epochs}, "
            f"step_budget_multiplier={step_budget_multiplier:.2f}"
        )

    lr = stage_cfg.get("lr", 1e-3)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=training_cfg.get("weight_decay", 1e-5),
    )
    scheduler = build_scheduler(optimizer, stage_cfg, steps_per_epoch)

    ema_cfg = training_cfg.get("ema", {}) or {}
    ema_enable = bool(ema_cfg.get("enable", True))
    ema_decay = float(ema_cfg.get("decay", 0.999))
    ema_eval = bool(ema_cfg.get("validate_with_ema", True))
    ema_save_ckpt = bool(ema_cfg.get("save_ema_checkpoint", True))
    ema: Optional[ExponentialMovingAverage] = ExponentialMovingAverage(model, ema_decay) if ema_enable else None
    if ema is not None:
        print(f"  [EMA] enabled decay={ema_decay:.6f}, eval={ema_eval}, save_ckpt={ema_save_ckpt}")

    warm_restart_cfg = stage_cfg.get("warm_restart", {}) or {}
    warm_restart_enable = bool(warm_restart_cfg.get("enable", stage == 2))
    warm_restart_epoch = int(warm_restart_cfg.get("epoch", 12))
    warm_restart_lr = float(warm_restart_cfg.get("restart_lr", lr))
    warm_restart_done = False

    grad_clip = training_cfg.get("gradient_clip", 1.0)
    monitor_name = stage_monitor_name(stage, stage_cfg)
    stage3_fbg_target = float(stage_cfg.get("monitor_target_fbg_chi2", 2.0))
    stage3_fbg_penalty = float(stage_cfg.get("monitor_fbg_penalty", 0.05))
    print(f"  [Model Selection] stage{stage} monitor = {monitor_name}")

    best_metric = float("inf")
    best_val_loss = float("inf")
    best_mae_t_val = float("inf")
    patience_counter = 0
    base_patience = int(stage_cfg.get("patience", 50))
    val_every = max(1, int(stage_cfg.get("val_every", 1)))  # validate every N epochs
    _last_val_metrics: Dict[str, Any] = {}  # cache for skipped val epochs
    if v_enabled:
        patience = max(2, int(math.ceil(base_patience * step_budget_multiplier)))
    else:
        patience = base_patience

    # Adaptive LR controller: replaces old lr_plateau / temp_first / post_warmup mechanisms
    adaptive_lr_cfg = stage_cfg.get("adaptive_lr", {}) or {}
    adaptive_lr_cfg.setdefault("max_lr", lr * 2.5)
    adaptive_lr_cfg.setdefault("min_lr", lr * 0.01)
    warmup_ep = int(stage_cfg.get("warmup_epochs", 5))
    adaptive_lr = AdaptiveLRController(optimizer, adaptive_lr_cfg, warmup_epochs=warmup_ep)
    # Legacy flags kept for backward compat but disabled
    lr_plateau_enable = False
    temp_first_enable = False
    post_warm_lr_enable = False
    lr_plateau_wait = 0
    lr_plateau_cd_left = 0

    start_epoch = 1
    if resume_state:
        start_epoch = max(1, int(resume_state.get("start_epoch", 1)))
        best_metric = float(resume_state.get("best_metric", float("inf")))
        best_val_loss = float(resume_state.get("best_val_loss", float("inf")))
        best_mae_t_val = float(resume_state.get("best_mae_T_val", float("inf")))
        best_mae_for_lr = best_mae_t_val
        opt_state = resume_state.get("optimizer_state")
        if opt_state is not None:
            try:
                optimizer.load_state_dict(opt_state)
                # After loading, reset LR to the stage-configured value so
                # the fresh scheduler takes control (prevents momentum/LR mismatch
                # that causes divergence when resuming mid-training).
                for _g in optimizer.param_groups:
                    _g["lr"] = lr
                print(f"  [Resume] Optimizer state restored; LR reset to config lr={lr:.2e}")
            except Exception as exc:
                print(f"  [Resume][WARN] Optimizer restore failed: {exc}")
        if ema is not None:
            ema_state = resume_state.get("ema_state")
            if ema_state is not None:
                ema.load_state_dict(ema_state)
                print("  [Resume] EMA state restored")
        print(
            f"  [Resume] Continue from epoch {start_epoch} / {epochs} "
            f"(best {monitor_name}={best_metric:.6f}, "
            f"best_mae_T_val={best_mae_t_val:.6f}, best_val_total={best_val_loss:.6f})"
        )

    if start_epoch > epochs:
        print(f"  [Resume] start_epoch={start_epoch} > configured epochs={epochs}; stage skipped.")
        dashboard.stage_complete(best_val_loss if math.isfinite(best_val_loss) else float("inf"))
        return best_val_loss

    for epoch in range(start_epoch, epochs + 1):
        dashboard.epoch_begin(epoch)
        tf_flags = stage_teacher_forcing_for_epoch(stage_cfg, epoch)
        model.set_teacher_forcing(*tf_flags)

        # (post_warmup_lr_decay removed; replaced by AdaptiveLRController)

        if stage == 2 and warm_restart_enable and (not warm_restart_done) and epoch == warm_restart_epoch:
            old_lr = float(optimizer.param_groups[0]["lr"])
            new_lr = max(1.0e-8, warm_restart_lr)
            if new_lr > 0 and abs(new_lr - old_lr) > 1e-12:
                for g in optimizer.param_groups:
                    g["lr"] = new_lr
                _scale_scheduler_base_lrs(scheduler, new_lr / max(old_lr, 1.0e-12))
                print(f"  [Warm Restart] stage2 epoch {epoch}: lr {old_lr:.3e} -> {new_lr:.3e}")
            warm_restart_done = True

        scale = physics_ramp_scale(epoch, ramp_cfg) if stage == 3 else 1.0
        effective_w = apply_physics_ramp(stage_w, scale) if (stage == 3 and ramp_cfg.get("enable", False)) else stage_w
        temp_focus_mul = 1.0
        if stage == 3:
            effective_w, temp_focus_mul = apply_stage3_temperature_focus(effective_w, epoch, stage_cfg)
        model.set_stage_weights(effective_w)
        if epoch == 1:
            print("  [DEBUG epoch 1] effective_w energy/fbg =", effective_w.get("energy"), effective_w.get("fbg"))
        if stage == 3 and abs(temp_focus_mul - 1.0) > 1e-12:
            print(f"  [Temp focus] stage3 epoch {epoch}: data_T multiplier={temp_focus_mul:.3f}")
        print_effective_stage_settings(stage, epoch, effective_w, tf_flags, scale)

        _max = training_cfg.get("max_validation_batches", 200)
        max_val_batches = _max if _max and _max > 0 else None  # 0 = unlimited

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler,
            device, stage, grad_clip, dashboard,
            max_validate_batches=max_val_batches,
            max_train_batches_per_epoch=steps_per_epoch if v_enabled else None,
            ema=ema,
            max_lr=float(adaptive_lr_cfg.get("max_lr", lr * 2.5)),
        )
        # validate + MAE in single pass — skip if not a val epoch
        do_val = (val_every <= 1) or (epoch % val_every == 0) or (epoch == epochs) or (epoch == start_epoch)
        if do_val:
            ema_applied = False
            if ema is not None and ema_eval:
                ema.store(model)
                ema.copy_to(model)
                ema_applied = True
            val_metrics = validate(model, val_loader, device, stage, loader_name="val",
                                   show_progress=True, compute_mae=True)
            if ema_applied:
                ema.restore(model)
            _last_val_metrics = val_metrics  # cache for skipped epochs
        else:
            val_metrics = _last_val_metrics  # reuse last validation result
            print(f"  [val_every={val_every}] Skipping validation (next val at epoch "
                  f"{epoch + (val_every - epoch % val_every if epoch % val_every != 0 else val_every)})")

        has_val = len(val_metrics) > 0
        mae_val = {"mae_T": val_metrics.get("mae_T", 0.0), "mae_eps": val_metrics.get("mae_eps", 0.0)}

        # train_metrics already has mae from train_one_epoch (validate train uses compute_mae=True)
        mae_train = {"mae_T": train_metrics.get("mae_T", 0.0), "mae_eps": train_metrics.get("mae_eps", 0.0)}

        val_total = val_metrics.get("total", float("inf")) if has_val else train_metrics.get("total", float("inf"))
        if monitor_name == "mae_T_val":
            monitor_value = mae_val["mae_T"]
        elif monitor_name == "mae_eps_val":
            monitor_value = mae_val["mae_eps"]
        elif monitor_name == "stage3_composite":
            fbg_val = float(val_metrics.get("fbg_chi2_mean", val_metrics.get("fbg", 0.0)))
            monitor_value = float(mae_val["mae_T"]) + stage3_fbg_penalty * max(0.0, fbg_val - stage3_fbg_target)
        else:
            monitor_value = val_total
        improved = monitor_value < best_metric
        improved_val_total = val_total < best_val_loss
        if improved_val_total:
            best_val_loss = val_total
        improved_mae_t = float(mae_val["mae_T"]) < best_mae_t_val
        if improved_mae_t:
            best_mae_t_val = float(mae_val["mae_T"])
        if do_val:  # only update checkpoint / patience on actual val epochs
            if improved:
                best_metric = monitor_value
                patience_counter = 0
                ckpt_path = checkpoint_dir / f"stage{stage}_best.pt"
                ckpt_model_state = (
                    ema.model_state_dict(model)
                    if (ema is not None and ema_save_ckpt)
                    else model.state_dict()
                )
                torch.save({
                    "stage": stage,
                    "epoch": epoch,
                    "model_state": ckpt_model_state,
                    "optimizer_state": optimizer.state_dict(),
                    "ema_state": ema.state_dict() if ema is not None else None,
                    "val_loss": best_val_loss,
                    "best_val_loss": best_val_loss,
                    "best_mae_T_val": best_mae_t_val,
                    "monitor_name": monitor_name,
                    "monitor_best": best_metric,
                    "train_metrics": train_metrics,
                    "val_metrics": val_metrics if has_val else train_metrics,
                }, ckpt_path)
            else:
                patience_counter += 1
                lr_plateau_wait += 1

        # Adaptive LR: auto grow/shrink based on monitor metric (only on val epochs)
        if do_val:
            adaptive_action = adaptive_lr.step(epoch, monitor_value, scheduler)
            if adaptive_action:
                print(f"  [AdaptiveLR] stage{stage} ep{epoch}: {adaptive_action}")

        # Log full record (incl. fbg_chi2_mean, fbg_weighted for self-check)
        if history is not None:
            global_epoch = len(history.records) + 1  # Continuous timeline for plot
            # #region agent log
            _sum_train = (
                train_metrics.get("data_weighted", 0) + train_metrics.get("fbg_weighted", 0)
                + train_metrics.get("pde_weighted", 0) + train_metrics.get("energy_weighted", 0)
                + train_metrics.get("rate_weighted", 0) + train_metrics.get("smooth_weighted", 0)
                + train_metrics.get("soc_feasibility_weighted", 0) + train_metrics.get("yield_strain_weighted", 0)
                + train_metrics.get("tikhonov_weighted", 0)
            )
            _sum_val = (
                (val_metrics if has_val else train_metrics).get("data_weighted", 0)
                + (val_metrics if has_val else train_metrics).get("fbg_weighted", 0)
                + (val_metrics if has_val else train_metrics).get("pde_weighted", 0)
                + (val_metrics if has_val else train_metrics).get("energy_weighted", 0)
                + (val_metrics if has_val else train_metrics).get("rate_weighted", 0)
                + (val_metrics if has_val else train_metrics).get("smooth_weighted", 0)
                + (val_metrics if has_val else train_metrics).get("soc_feasibility_weighted", 0)
                + (val_metrics if has_val else train_metrics).get("yield_strain_weighted", 0)
                + (val_metrics if has_val else train_metrics).get("tikhonov_weighted", 0)
            )
            _dbg("record_sum_check", {
                "train_total": train_metrics.get("total"), "sum_train_weighted": _sum_train,
                "train_diff": abs(train_metrics.get("total", 0) - _sum_train) if train_metrics.get("total") else 0,
                "val_total": val_total, "sum_val_weighted": _sum_val,
                "val_diff": abs(val_total - _sum_val) if val_total != float("inf") else 0,
                "epoch": epoch, "stage": stage, "global_epoch": global_epoch,
            }, "H1")
            # #endregion agent log
            record = {
                "global_epoch": global_epoch,
                "train_total": train_metrics.get("total", 0),
                "val_total": val_total,
                "val_loss": val_total,
                "best_val": best_val_loss,
                "best_mae_T_val": best_mae_t_val,
                "monitor_name": monitor_name,
                "monitor_value": float(monitor_value),
                "monitor_best": float(best_metric),
                "lr": optimizer.param_groups[0]["lr"],
                "mae_T_train": mae_train["mae_T"],
                "mae_T_val": mae_val["mae_T"],
                "mae_eps_train": mae_train["mae_eps"],
                "mae_eps_val": mae_val["mae_eps"],
                "train_fbg_chi2_mean": train_metrics.get("fbg_chi2_mean", train_metrics.get("fbg", 0.0)),
                "train_fbg_weighted": train_metrics.get("fbg_weighted", 0.0),
                "val_fbg_chi2_mean": (val_metrics if has_val else train_metrics).get("fbg_chi2_mean", (val_metrics if has_val else train_metrics).get("fbg", 0.0)),
                "val_fbg_weighted": (val_metrics if has_val else train_metrics).get("fbg_weighted", 0.0),
            }
            record.update({f"train_{k}": v for k, v in train_metrics.items() if isinstance(v, (int, float))})
            record.update({f"val_{k}": v for k, v in (val_metrics if has_val else train_metrics).items() if isinstance(v, (int, float))})
            history.append(stage, epoch, record)

        display_val = val_metrics if has_val else train_metrics
        dashboard.epoch_end(
            epoch, train_metrics, display_val,
            optimizer.param_groups[0]['lr'], improved,
        )

        # Print weighted physics contribution + FBG self-check (target: χ²≈0.5–2, fbg 5–30% of total)
        fbg_chi2_mean = train_metrics.get("fbg_chi2_mean", 0.0)
        fbg_weighted = train_metrics.get("fbg_weighted", 0.0)
        val_fbg_chi2 = (val_metrics if has_val else train_metrics).get("fbg_chi2_mean", 0.0)
        contrib_pde = train_metrics.get("pde_weighted", 0.0)
        contrib_energy = train_metrics.get("energy_weighted", 0.0)
        physics_total = fbg_weighted + contrib_pde + contrib_energy
        total_loss = max(train_metrics.get("total", 1e-9), 1e-9)
        physics_pct = 100.0 * physics_total / total_loss
        fbg_pct = 100.0 * fbg_weighted / total_loss
        print(f"      fbg_chi2_mean: train={fbg_chi2_mean:.4f} val={val_fbg_chi2:.4f} (target 0.5–2), fbg_weighted={fbg_weighted:.4e} ({fbg_pct:.1f}% of total)")
        print(f"      physics contrib: w_fbg*fbg={fbg_weighted:.4e}, w_pde*pde={contrib_pde:.4e}, "
              f"w_energy*energy={contrib_energy:.4e}  (physics % of total: {physics_pct:.1f}%)")
        raw_total = train_metrics.get("raw_total_loss", train_metrics.get("total", 0.0))
        fit_idx = train_metrics.get("normalized_fit_loss", 0.0)
        raw_total_val = (val_metrics if has_val else train_metrics).get("raw_total_loss", val_total)
        fit_idx_val = (val_metrics if has_val else train_metrics).get("normalized_fit_loss", 0.0)
        print(f"      dual metrics: raw_total train={raw_total:.6f}, val={raw_total_val:.6f} | "
              f"normalized_fit train={fit_idx:.6f}, val={fit_idx_val:.6f}")
        if stage == 3:
            print(f"      [Stage3] total loss can ↑ (physics ramp + data_T multiplier); watch mae_T_val & normalized_fit (val fit ↓ = good)")
        # PDE/Energy diagnostics: train vs val Q_scale, E_scale, residual mean
        q_tr = train_metrics.get("_Q_scale_mean")
        e_tr = train_metrics.get("_E_scale_mean")
        q_val = (val_metrics if has_val else {}).get("_Q_scale_mean")
        e_val = (val_metrics if has_val else {}).get("_E_scale_mean")
        rp_tr = train_metrics.get("_pde_residual_abs_mean")
        re_tr = train_metrics.get("_energy_residual_abs_mean")
        rp_val = (val_metrics if has_val else {}).get("_pde_residual_abs_mean")
        re_val = (val_metrics if has_val else {}).get("_energy_residual_abs_mean")
        if q_tr is not None and e_tr is not None:
            qv = f"val={q_val:.2e}" if q_val is not None else "val=—"
            ev = f"val={e_val:.2e}" if e_val is not None else "val=—"
            rpv = f"val={rp_val:.2e}" if rp_val is not None else "val=—"
            rev = f"val={re_val:.2e}" if re_val is not None else "val=—"
            print(f"      PDE/Energy scale: PDE_scale train={q_tr:.2e} {qv}  E_scale train={e_tr:.2e} {ev}")
            print(f"      PDE/Energy residual mean: pde train={rp_tr:.2e} {rpv}  energy train={re_tr:.2e} {rev}")

        # Print MAE, MSE every 5 epochs (data_T, data_eps = MSE)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs or improved:
            mse_T_tr = train_metrics.get("data_T", 0)
            mse_T_val = (val_metrics if has_val else train_metrics).get("data_T", 0)
            mse_eps_tr = train_metrics.get("data_eps", 0)
            mse_eps_val = (val_metrics if has_val else train_metrics).get("data_eps", 0)
            print(f"      MAE_T: train={mae_train['mae_T']:.4f}, val={mae_val['mae_T']:.4f}  │  "
                  f"MAE_ε: train={mae_train['mae_eps']:.4e}, val={mae_val['mae_eps']:.4e}")
            print(f"      MSE_T: train={mse_T_tr:.4e}, val={mse_T_val:.4e}  │  "
                  f"MSE_ε: train={mse_eps_tr:.4e}, val={mse_eps_val:.4e}")

        if stage == 3:
            mae_marker = " ★" if improved_mae_t else ""
            val_marker = " ★" if improved_val_total else ""
            print(
                "      Stage3 BEST: "
                f"BEST(mae_T_val)={best_mae_t_val:.6f}{mae_marker}  │  "
                f"BEST(val_total)={best_val_loss:.6f}{val_marker}"
            )

        if patience_counter >= patience:
            print(f"\n  Early stopping: no improvement for {patience} epochs.")
            break

        # End-of-epoch MPS memory release (prevents accumulation that hangs GPU at ~epoch 7)
        if device.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

    # Sanity: loss decrease summary
    recs = [r for r in (history.records if history else []) if r.get("stage") == stage]
    if len(recs) >= 2:
        first_val = recs[0].get("val_total", recs[0].get("val_loss", float("nan")))
        last_val = recs[-1].get("val_total", recs[-1].get("val_loss", float("nan")))
        if first_val > 0 and last_val > 0:
            pct = 100 * (first_val - last_val) / first_val
            status = "✓" if pct > 0 else "−" if pct < -5 else "≈"
            print(f"    Loss change: val {first_val:.4f} → {last_val:.4f} ({status} {pct:+.1f}%)")

    dashboard.stage_complete(best_val_loss)
    return best_val_loss


def generate_data(config: dict, device: torch.device):
    """Generate training data from selected source. Returns (loaders, samples, datasets)."""
    data_cfg = config.get("data", {})
    fbg_cfg = config.get("fbg", {})
    batt_cfg = config.get("battery", {})
    source = str(data_cfg.get("source", "synthetic")).strip().lower()

    # Keep generator physics/noise aligned with config to avoid train-target mismatch.
    ectm_cfg = ECTMConfig(
        rho=float(batt_cfg.get("rho", 2500.0)),
        Cp=float(batt_cfg.get("Cp", 1000.0)),
        k_thermal=float(batt_cfg.get("k_thermal", 1.0)),
        h_conv=float(batt_cfg.get("h_conv", 10.0)),
        T_ambient=float(batt_cfg.get("T_ambient", 298.15)),
        thickness=float(batt_cfg.get("thickness", 0.01)),
        width=float(batt_cfg.get("width", 0.1)),
        height=float(batt_cfg.get("height", 0.2)),
        n_spatial=int(data_cfg.get("spatial_points", 50)),
        alpha_CTE=float(batt_cfg.get("alpha_CTE", 10.0e-6)),
        capacity=float(batt_cfg.get("capacity", 50.0)),
        R0=float(batt_cfg.get("internal_resistance", 0.02)),
        lambda_B=float(fbg_cfg.get("lambda_B", 1550.0e-9)),
        K_epsilon=float(fbg_cfg.get("K_epsilon", 0.78)),
        K_T=float(fbg_cfg.get("K_T", 7.22e-6)),
        noise_std=float(fbg_cfg.get("noise_std", 1.0e-12)),
    )
    noise_cfg = NoiseConfig(
        white_std=float(fbg_cfg.get("noise_std", 1.0e-12)),
    )
    cycle_name = data_cfg.get("driving_cycle", "UDDS")
    num_cycles = data_cfg.get("num_cycles", 50)
    dt = data_cfg.get("time_step", 0.01)
    if source == "synthetic":
        gen = FBGSignalGenerator(ectm_config=ectm_cfg, noise_config=noise_cfg)

        all_cycles = ["UDDS", "WLTP", "highway_overtake", "emergency_braking"]
        if cycle_name not in all_cycles:
            all_cycles = [cycle_name]

        repeats = max(1, num_cycles // len(all_cycles))

        print(f"\n{'─' * 60}")
        print(f"  DATA GENERATION (DFN-class ECTM Simulator)")
        print(f"{'─' * 60}")
        print(f"  Source: synthetic")
        print(f"  Cycles: {all_cycles}")
        print(f"  Repeats per cycle: {repeats}")
        print(f"  Time step: {dt} s")
        print(f"  Total simulations: {repeats * len(all_cycles)}")

        t0 = time.time()
        samples = gen.generate_dataset(
            cycle_names=all_cycles,
            num_repeats=repeats,
            dt=dt,
        )
        gen_time = time.time() - t0
        print(f"  Generated {len(samples)} simulations in {gen_time:.1f}s")

        # Show signal statistics for first sample of each type
        print(f"\n  Signal Statistics:")
        seen = set()
        for s in samples:
            cname = s.get("cycle_name", s.get("run_id", "unknown"))
            base_name = cname.split("_rep")[0] if "_rep" in cname else cname
            if base_name in seen:
                continue
            seen.add(base_name)
            stats = gen.signal_statistics(s)
            print(f"    {base_name:25s}: SNR={stats['snr_db']:>6.1f}dB, "
                  f"ΔT_max={stats['T_max']:.3f}K, ε_max={stats['eps_max']:.2e}")
    elif source == "npz":
        # Load from a pre-generated bundle directory (fast: ~1s vs 10min for synthetic)
        npz_path = str(data_cfg.get("npz_path", "")).strip()
        if not npz_path:
            # Auto-pick the newest bundle with 60 files
            import glob as _glob
            bundles = sorted(_glob.glob("data/trained_data-*"))
            if not bundles:
                raise FileNotFoundError("No cached data bundles found in data/. Set data.npz_path or use source: synthetic")
            npz_path = bundles[-1]
        print(f"\n{'─' * 60}")
        print(f"  DATA LOADING (Cached NPZ Bundle)")
        print(f"{'─' * 60}")
        print(f"  Source: {npz_path}")
        t0 = time.time()
        npz_files = sorted(Path(npz_path).glob("*.npz"))
        if not npz_files:
            raise FileNotFoundError(f"No .npz files found in {npz_path}")
        samples = []
        for npz_file in npz_files:
            raw = np.load(str(npz_file), allow_pickle=True)
            s: Dict[str, Any] = {}
            for k in raw.files:
                v = raw[k]
                if v.ndim == 0:
                    try:
                        s[k] = v.item()
                    except Exception:
                        s[k] = str(v)
                else:
                    s[k] = torch.as_tensor(v.astype(np.float32) if v.dtype.kind == 'f' else v)
            if "run_id" not in s:
                s["run_id"] = npz_file.stem
            samples.append(s)
        load_time = time.time() - t0
        print(f"  Loaded {len(samples)} samples in {load_time:.1f}s")
    elif source == "interrogator":
        i_cfg = data_cfg.get("interrogator", {}) or {}
        print(f"\n{'─' * 60}")
        print(f"  DATA LOADING (Interrogator Standard Input)")
        print(f"{'─' * 60}")
        print(f"  Source: interrogator")
        print(f"  Path: {i_cfg.get('path', '<unset>')}")
        print(f"  Format: {i_cfg.get('format', 'auto')}")
        print(f"  Require targets: {bool(i_cfg.get('require_targets', True))}")
        print(f"  Time step (default): {dt} s")
        t0 = time.time()
        samples = load_interrogator_samples(i_cfg, dt_default=dt)
        load_time = time.time() - t0
        print(f"  Loaded {len(samples)} interrogator runs in {load_time:.1f}s")
    else:
        raise ValueError(f"Unsupported data.source '{source}'. Use 'synthetic', 'npz', or 'interrogator'.")

    window_size = config.get("model", {}).get("input_window", 128)
    train_ds, val_ds, test_ds = split_dataset(
        samples,
        train_frac=data_cfg.get("train_split", 0.7),
        val_frac=data_cfg.get("val_split", 0.15),
        window_size=window_size,
        stride=window_size // 2,
    )
    print(f"\n  Dataset split:")
    print(f"    Train: {len(train_ds):>6d} windows")
    print(f"    Val:   {len(val_ds):>6d} windows")
    print(f"    Test:  {len(test_ds):>6d} windows")
    print(f"{'─' * 60}\n")

    batch_size = config.get("training", {}).get("batch_size", 32)
    num_workers = config.get("training", {}).get("num_workers", 0)
    hard_sampling_cfg = config.get("training", {}).get("hard_sampling", {}) or {}
    if bool(hard_sampling_cfg.get("enable", False)):
        print(
            "  [Hard Sampling] enabled "
            f"(power={float(hard_sampling_cfg.get('power', 1.0)):.2f}, "
            f"mix_uniform={float(hard_sampling_cfg.get('mix_uniform', 0.2)):.2f})"
        )

    loaders = create_dataloaders(
        train_ds,
        val_ds,
        test_ds,
        batch_size,
        num_workers,
        hard_sampling_cfg=hard_sampling_cfg,
    )
    return loaders, samples, (train_ds, val_ds, test_ds)


def main():
    parser = argparse.ArgumentParser(description="FBG-PhysNet Training")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--stage", type=int, default=0, help="Start from stage (0=all)")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint to resume from")
    parser.add_argument("--plot-only", action="store_true", help="Re-plot training curves from existing log and exit")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    log_dir = Path(config.get("log_dir", "./logs"))
    if args.plot_only:
        history = TrainingHistory(log_dir)
        log_path = history.log_file
        if log_path.exists():
            with open(log_path) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("{"):
                        history.records.append(json.loads(line))
            plot_training_curves(history, log_dir)
            print(f"  Re-plotted {len(history.records)} records → {log_dir / 'training_curves.png'}")
        else:
            print(f"  [ERROR] Log not found: {log_path}")
        return

    device = get_device(config)
    print(f"\n{'═' * 60}")
    print(f"  FBG-PhysNet Training Pipeline")
    print(f"{'═' * 60}")
    print(f"  Device: {device}")
    print(f"  Seed: {config.get('seed', 42)}")

    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = DynOpticRWKV.from_config(args.config).to(device)
    print(f"\n{model.model_summary()}")

    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"  Resumed from {args.resume}")
        print(f"    Stage {ckpt.get('stage')}, Epoch {ckpt.get('epoch')}, "
              f"Val loss {ckpt.get('val_loss', 'N/A')}")

    (train_loader, val_loader, test_loader), samples, (train_ds, val_ds, test_ds) = generate_data(config, device)

    if not data_sanity_check(samples, train_ds, val_ds, test_ds, config=config):
        sys.exit(1)

    # Archive generated data before training (for reproducibility and rollback).
    data_cfg = config.get("data", {}) or {}
    archive_cfg = data_cfg.get("archive", {}) or {}
    save_bundle = bool(archive_cfg.get("save_before_training", True))
    cleanup_on_fail = bool(archive_cfg.get("cleanup_on_failure", True))
    bundle_dir: Optional[Path] = None
    if save_bundle:
        bundle_dir = save_training_data_bundle(samples, config)

    # Option A: physical-scale physics loss (de-normalize before FBG/PDE/energy)
    model.set_norm_stats(train_ds.norm_stats)
    print("  ✓ norm_stats set for physical-scale physics loss (Option A)")
    # Diagnostic: print physical signal scales to verify FBG chi2 expectations
    ns = train_ds.norm_stats
    mean_dl, std_dl = ns.get("delta_lambda", (0.0, 1.0))
    mean_T, std_T   = ns.get("T_true",       (0.0, 1.0))
    mean_eps, std_eps = ns.get("epsilon_true",(0.0, 1.0))
    mean_Q, std_Q   = ns.get("Q",            (0.0, 1.0))
    lB = model.physics_loss.lambda_B.item()
    srel = model.physics_loss.sigma_rel.item()
    KT = model.physics_loss.K_T.item()
    Ke = model.physics_loss.K_epsilon.item()
    print(f"  [NormStats] Δλ: mean={mean_dl:.3e} m, std={std_dl:.3e} m  "
          f"(relative_shift_mean={mean_dl/lB:.4f}, std={std_dl/lB:.4f})")
    print(f"  [NormStats] T  : mean={mean_T:.3f} K (ΔT), std={std_T:.4f} K")
    print(f"  [NormStats] ε  : mean={mean_eps:.3e}, std={std_eps:.3e}")
    print(f"  [NormStats] Q  : mean={mean_Q:.3e} W/m³, std={std_Q:.3e} W/m³")
    print(f"  [FBG params] λ_B={lB:.4e} m, K_T={KT:.4e} 1/K, K_ε={Ke:.4f}, σ_rel={srel:.4e}")
    # Expected FBG chi2 at perfect prediction: should be ≈1 (noise-limited)
    # T contribution per 1K error: (K_T/σ_rel)^2 = (K_T*std_T/σ_rel)^2 per normalized-unit error
    t_sens = KT * std_T / srel
    e_sens = Ke * std_eps / srel
    print(f"  [FBG sensitivity] χ² per σ_T (={std_T:.3f}K) error = {t_sens**2:.4f},  "
          f"χ² per σ_ε (={std_eps:.3e}) error = {e_sens**2:.4f}")
    print(f"  [FBG] Expected χ² range: ≈1 (noise-lim) to {1 + t_sens**2 + e_sens**2:.2f} (1-σ pred error)")

    # Physics audit using real batch (same denorm + σ_rel as training)
    _physics_audit(model, train_loader, device, stage=1)

    ckpt_dir = Path(config.get("checkpoint_dir", "./checkpoints"))
    log_dir = Path(config.get("log_dir", "./logs"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    history = TrainingHistory(log_dir)
    with open(history.log_file, "w") as f:
        f.write(f"FBG-PhysNet Training Log - {datetime.now().isoformat()}\n")
        f.write(f"Config: {args.config}\n")
        f.write(f"Device: {device}\n\n")

    training_cfg = config.get("training", {})
    stages = [1, 2, 3] if args.stage == 0 else [args.stage]

    total_t0 = time.time()
    stage_results = {}

    try:
        for stage in stages:
            stage_key = f"stage{stage}"
            stage_cfg = training_cfg.get(stage_key, {})
            resume_state = None
            if ckpt is not None and int(ckpt.get("stage", -1)) == stage:
                current_monitor = stage_monitor_name(stage, stage_cfg)
                saved_monitor = ckpt.get("monitor_name")
                if saved_monitor == current_monitor and "monitor_best" in ckpt:
                    resume_best = float(ckpt.get("monitor_best", float("inf")))
                elif current_monitor == "val_total":
                    resume_best = float(ckpt.get("val_loss", float("inf")))
                else:
                    # Avoid mixing metrics (e.g., old val_total ckpt with new mae_T_val monitor).
                    resume_best = float("inf")
                resume_state = {
                    "start_epoch": int(ckpt.get("epoch", 0)) + 1,
                    "best_metric": resume_best,
                    "best_val_loss": float(ckpt.get("best_val_loss", ckpt.get("val_loss", float("inf")))),
                    "best_mae_T_val": float(
                        ckpt.get(
                            "best_mae_T_val",
                            ((ckpt.get("val_metrics") or {}).get("mae_T", float("inf")))
                        )
                    ),
                    "optimizer_state": ckpt.get("optimizer_state"),
                    "ema_state": ckpt.get("ema_state"),
                }
                print(
                    f"  [Resume] stage{stage} monitor={current_monitor}, "
                    f"loaded_best={resume_best if math.isfinite(resume_best) else 'inf'}"
                )
            best = train_stage(
                model, train_loader, val_loader, stage,
                stage_cfg, config, device, ckpt_dir,
                history=history,
                resume_state=resume_state,
            )
            stage_results[stage] = best
    except Exception:
        if cleanup_on_fail and bundle_dir is not None and bundle_dir.exists():
            shutil.rmtree(bundle_dir, ignore_errors=True)
            print(f"  [Cleanup] Training failed; removed data bundle: {bundle_dir}")
        raise

    total_time = time.time() - total_t0

    plot_training_curves(history, log_dir)

    final_path = ckpt_dir / "dynoptic_rwkv_final.pt"
    torch.save({
        "model_state": model.state_dict(),
        "config": config,
        "stage_results": stage_results,
    }, final_path)

    print(f"\n{'═' * 60}")
    print(f"  TRAINING COMPLETE")
    print(f"{'═' * 60}")
    print(f"  Total time: {str(timedelta(seconds=int(total_time)))}")
    for s, loss in stage_results.items():
        print(f"  Stage {s} best val loss: {loss:.6f}")
    print(f"  Final model saved to: {final_path}")
    print(f"{'═' * 60}\n")


if __name__ == "__main__":
    main()
