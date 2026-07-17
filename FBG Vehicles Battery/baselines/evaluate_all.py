"""Evaluate FBG-PhysNet and baselines on a shared test set."""

import sys, json, time, math, glob
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent))
from baselines.models import BASELINES
from baselines.train_baseline import load_samples, get_norm_stats
from data.dataset import split_dataset, create_dataloaders

CKPT_DIR    = Path("/root/dynoptic/checkpoints")
WINDOW_SIZE = 128
BATCH_SIZE  = 128
NUM_WORKERS = 8
K_EPS = 1.209e-3
K_T   = 1.120e-11


def auto_data_path():
    base = Path("/root/dynoptic/data")
    dirs = sorted(base.glob("trained_data-*"))
    if not dirs:
        raise FileNotFoundError("No trained_data-* directories found in /root/dynoptic/data/")
    return str(dirs[-1])


DATA_PATH = auto_data_path()


def model_forward(model, batch):
    """Call model with correct interface (dict for baselines, tensor for DynOptic)."""
    from models.dynoptic_rwkv import DynOpticRWKV
    if isinstance(model, DynOpticRWKV):
        out = model(batch["delta_lambda"])
        return {"T_hat": out["T_hat"],
                "eps_hat": out.get("eps_hat", out.get("epsilon_hat"))}
    return model(batch)


def compute_metrics(model, loader, device, T_stats, eps_stats):
    T_mean, T_std     = T_stats
    eps_mean, eps_std = eps_stats
    model.eval()

    sq_T = sq_eps = abs_T = abs_eps = 0.0
    ct_T_sum = ct_eps_sum = 0.0
    n = 0

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()
                     if isinstance(v, torch.Tensor)}
            out = model_forward(model, batch)
            T_hat   = out["T_hat"]
            eps_hat = out["eps_hat"]
            T_true  = batch["T_true"]
            eps_true = batch["epsilon_true"]
            if T_true.dim() == 2:
                T_true   = T_true.unsqueeze(-1)
                eps_true = eps_true.unsqueeze(-1)

            T_hat_p    = T_hat   * T_std   + T_mean
            T_true_p   = T_true  * T_std   + T_mean
            eps_hat_p  = eps_hat * eps_std + eps_mean
            eps_true_p = eps_true * eps_std + eps_mean

            eT  = (T_hat_p   - T_true_p  ).float().reshape(-1).cpu().numpy()
            eE  = (eps_hat_p - eps_true_p).float().reshape(-1).cpu().numpy()
            sT  = T_true_p.float().reshape(-1).cpu().numpy()
            sE  = eps_true_p.float().reshape(-1).cpu().numpy()

            sq_T   += (eT ** 2).mean()
            sq_eps += (eE ** 2).mean()
            abs_T  += np.abs(eT).mean()
            abs_eps += np.abs(eE).mean()

            # Cross-talk: correlation of T-error with ε-signal and vice versa
            if sE.std() > 1e-15:
                ct_T_sum += abs(float(np.corrcoef(eT, sE)[0, 1]))
            if sT.std() > 1e-15:
                ct_eps_sum += abs(float(np.corrcoef(eE, sT)[0, 1]))
            n += 1

    nb = max(n, 1)
    return {
        "rmse_T":     math.sqrt(sq_T   / nb),
        "rmse_eps":   math.sqrt(sq_eps / nb),
        "mae_T":      abs_T   / nb,
        "mae_eps":    abs_eps / nb,
        "ct_T_pct":   ct_T_sum   / nb * 100,
        "ct_eps_pct": ct_eps_sum / nb * 100,
        "ct_avg_pct": (ct_T_sum + ct_eps_sum) / nb / 2 * 100,
    }


def measure_latency_ms(model, device, n_warm=50, n_measure=500):
    model.eval()
    dummy = {"delta_lambda": torch.randn(1, WINDOW_SIZE, 1).to(device)}
    with torch.no_grad():
        for _ in range(n_warm): model_forward(model, dummy)
        if device.type == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_measure): model_forward(model, dummy)
        if device.type == "cuda": torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_measure * 1000


def state_memory_mb(model):
    """RWKV recurrent state; LSTM h+c; Transformer = stateless per window."""
    if hasattr(model, "lstm"):
        l = model.lstm
        return l.num_layers * 2 * l.hidden_size * 2 * 4 / 1024 / 1024
    return 0.0


def param_mb(model):
    return sum(p.numel() for p in model.parameters()) * 4 / 1024 / 1024


def load_dynoptic(device):
    """Load our main model from stage3_best.pt."""
    ckpt_path = CKPT_DIR / "stage3_best.pt"
    if not ckpt_path.exists():
        print(f"  [SKIP] {ckpt_path} not found")
        return None
    try:
        from models.dynoptic_rwkv import DynOpticRWKV
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        # Match exact architecture used in training (inferred from checkpoint shapes)
        model = DynOpticRWKV(d_model=256, d_ff=1024, head_hidden=128,
                             thermal_layers=4, strain_layers=4,
                             rwkv7_num_heads=4)
        sd = (ckpt.get("model_state") or ckpt.get("model")
              or ckpt.get("state_dict") or ckpt)
        model.load_state_dict(sd, strict=False)
        model.to(device)
        return model
    except Exception as e:
        print(f"  [WARN] Could not load DynOpticRWKV: {e}")
        return None


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    if device.type == "cuda":
        print(f"GPU:    {torch.cuda.get_device_name(0)}")

    # ── Build test loader (same split as training) ──────────────────────────
    print(f"Data: {DATA_PATH}")
    samples = load_samples(DATA_PATH)
    T_stats, eps_stats = get_norm_stats(samples)
    train_ds, val_ds, test_ds = split_dataset(
        samples, train_frac=0.70, val_frac=0.15,
        window_size=WINDOW_SIZE, stride=WINDOW_SIZE // 2,
    )
    _, _, test_loader = create_dataloaders(
        train_ds, val_ds, test_ds,
        batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
    )
    print(f"Test samples: {len(test_ds)}")

    results = {}

    # ── 1. DynOpticRWKV ─────────────────────────────────────────────────────
    print("\n[1] Evaluating DynOpticRWKV (our model) ...")
    m = load_dynoptic(device)
    if m is not None:
        r = compute_metrics(m, test_loader, device, T_stats, eps_stats)
        r["latency_ms"] = measure_latency_ms(m, device)
        r["state_mb"]   = state_memory_mb(m)
        r["param_mb"]   = param_mb(m)
        results["DynOptic-RWKV7"] = r
        print(f"  RMSE_T={r['rmse_T']:.4f}K  MAE_T={r['mae_T']:.4f}K  "
              f"RMSE_ε={r['rmse_eps']*1e6:.2f}µε  CT={r['ct_avg_pct']:.1f}%  "
              f"Lat={r['latency_ms']:.2f}ms")

    # ── 2-5. Baselines ───────────────────────────────────────────────────────
    for i, (name, cls) in enumerate(BASELINES.items(), 2):
        print(f"\n[{i}] Evaluating {name} ...")
        cp = CKPT_DIR / f"baseline_{name}_best.pt"
        if not cp.exists():
            print(f"  [SKIP] {cp} not found")
            continue
        ckpt = torch.load(cp, map_location=device, weights_only=False)
        mdl  = cls().to(device)
        mdl.load_state_dict(ckpt["state_dict"])
        # Use norm stats saved during baseline training
        ts  = ckpt.get("T_stats",   T_stats)
        es  = ckpt.get("eps_stats", eps_stats)
        r   = compute_metrics(mdl, test_loader, device, ts, es)
        r["latency_ms"] = measure_latency_ms(mdl, device)
        r["state_mb"]   = state_memory_mb(mdl)
        r["param_mb"]   = param_mb(mdl)
        results[name]   = r
        print(f"  RMSE_T={r['rmse_T']:.4f}K  MAE_T={r['mae_T']:.4f}K  "
              f"RMSE_ε={r['rmse_eps']*1e6:.2f}µε  CT={r['ct_avg_pct']:.1f}%  "
              f"Lat={r['latency_ms']:.2f}ms")

    # ── Print table ──────────────────────────────────────────────────────────
    print("\n" + "="*95)
    print(f"  {'Model':<18} {'RMSE_T(K)':>10} {'MAE_T(K)':>10} "
          f"{'RMSE_ε(µε)':>12} {'CT(%)':>8} {'Lat(ms)':>9} {'Params(MB)':>11}")
    print("-"*95)
    for name, r in results.items():
        tag = " ◀ OURS" if name == "DynOptic-RWKV7" else ""
        print(f"  {name:<18} {r['rmse_T']:>10.4f} {r['mae_T']:>10.4f} "
              f"{r['rmse_eps']*1e6:>12.2f} {r['ct_avg_pct']:>8.1f} "
              f"{r['latency_ms']:>9.2f} {r['param_mb']:>11.1f}{tag}")
    print("="*95)

    # ── Relative improvements ────────────────────────────────────────────────
    if "DynOptic-RWKV7" in results:
        ours = results["DynOptic-RWKV7"]
        print("\n  vs baselines (RMSE_T ↓ = better, Latency ↓ = better):")
        for name, r in results.items():
            if name == "DynOptic-RWKV7": continue
            imp_rmse = (r["rmse_T"] - ours["rmse_T"]) / r["rmse_T"] * 100
            imp_lat  = (r["latency_ms"] - ours["latency_ms"]) / r["latency_ms"] * 100
            print(f"    vs {name:<14}: RMSE_T ↓{imp_rmse:.1f}%  Latency ↓{imp_lat:.1f}%")

    # ── Save JSON ────────────────────────────────────────────────────────────
    def _to_py(obj):
        """Convert numpy/torch scalars to plain Python for JSON."""
        if hasattr(obj, "item"):
            return obj.item()
        if isinstance(obj, float):
            return float(obj)
        return obj

    out = CKPT_DIR / "comparison_results.json"
    with open(out, "w") as f:
        json.dump({k: {kk: _to_py(vv) for kk, vv in v.items()}
                   for k, v in results.items()}, f, indent=2)
    print(f"\n  Saved → {out}")

if __name__ == "__main__":
    main()
