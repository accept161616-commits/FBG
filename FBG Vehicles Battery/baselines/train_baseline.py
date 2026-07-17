"""Train a baseline model on the same HIL windows as FBG-PhysNet."""

import argparse, sys, json, time, math, glob
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent))
from baselines.models import BASELINES
from data.dataset import split_dataset, create_dataloaders

K_EPS = 1.209e-3
K_T   = 1.120e-11


def load_samples(npz_path: str) -> List[Dict]:
    files = sorted(Path(npz_path).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz files in {npz_path}")
    samples = []
    for f in files:
        raw = np.load(str(f), allow_pickle=True)
        s: Dict[str, Any] = {}
        for k in raw.files:
            v = raw[k]
            if v.ndim == 0:
                try:    s[k] = v.item()
                except: s[k] = str(v)
            else:
                s[k] = torch.as_tensor(
                    v.astype(np.float32) if v.dtype.kind == 'f' else v)
        s.setdefault("run_id", f.stem)
        samples.append(s)
    print(f"  Loaded {len(samples)} NPZ samples from {npz_path}")
    return samples


def get_norm_stats(samples):
    """Compute mean/std for T and ε across all samples (same as main training)."""
    all_T   = torch.cat([s["T_true"].reshape(-1)       for s in samples])
    all_eps = torch.cat([s["epsilon_true"].reshape(-1)  for s in samples])
    return (all_T.mean().item(),   all_T.std().item()), \
           (all_eps.mean().item(), all_eps.std().item())


def fbg_loss(T_hat, eps_hat, dlambda):
    pred = K_EPS * eps_hat + K_T * T_hat
    return ((pred - dlambda) ** 2).mean()


def train_one(model_name, cfg, device):
    print(f"\n{'='*60}\n  Baseline: {model_name}\n{'='*60}")

    samples = load_samples(cfg["data_path"])
    T_stats, eps_stats = get_norm_stats(samples)
    print(f"  NormStats T:  mean={T_stats[0]:.3f}  std={T_stats[1]:.4f}")
    print(f"  NormStats ε:  mean={eps_stats[0]:.2e}  std={eps_stats[1]:.2e}")

    train_ds, val_ds, test_ds = split_dataset(
        samples,
        train_frac=0.70,
        val_frac=0.15,
        window_size=cfg["window_size"],
        stride=cfg["window_size"] // 2,
    )
    train_loader, val_loader, _ = create_dataloaders(
        train_ds, val_ds, test_ds,
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
    )
    print(f"  Train={len(train_ds)}  Val={len(val_ds)}  Test={len(test_ds)}")

    model = BASELINES[model_name]().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {n_params:,}")

    opt = AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sch = CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=1e-6)

    T_mean, T_std     = T_stats
    eps_mean, eps_std = eps_stats

    best_mae_T = float("inf")
    ckpt_path  = Path(cfg["ckpt_dir"]) / f"baseline_{model_name}_best.pt"
    history    = []

    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        t0 = time.time()
        total_loss = n_bat = 0

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()
                     if isinstance(v, torch.Tensor)}

            out     = model(batch)
            T_hat   = out["T_hat"]
            eps_hat = out["eps_hat"]
            T_true  = batch["T_true"]
            eps_true = batch["epsilon_true"]
            if T_true.dim() == 2:
                T_true   = T_true.unsqueeze(-1)
                eps_true = eps_true.unsqueeze(-1)

            loss = (((T_hat - T_true)**2).mean() +
                    ((eps_hat - eps_true)**2).mean() +
                    0.05 * fbg_loss(T_hat, eps_hat, batch["delta_lambda"]))

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
            n_bat += 1

        sch.step()
        avg_loss = total_loss / max(n_bat, 1)

        # ── Validation ────────────────────────────────────────────
        model.eval()
        sum_mae_T = sum_mae_eps = n_v = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()
                         if isinstance(v, torch.Tensor)}
                out = model(batch)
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

                sum_mae_T   += (T_hat_p - T_true_p).abs().mean().item()
                sum_mae_eps += (eps_hat_p - eps_true_p).abs().mean().item()
                n_v += 1

        mae_T   = sum_mae_T   / max(n_v, 1)
        mae_eps = sum_mae_eps / max(n_v, 1)
        star = ""
        if mae_T < best_mae_T:
            best_mae_T = mae_T
            torch.save({"model_name": model_name, "epoch": ep,
                        "state_dict": model.state_dict(),
                        "mae_T_val": mae_T, "mae_eps_val": mae_eps,
                        "T_stats": T_stats, "eps_stats": eps_stats},
                       ckpt_path)
            star = " ★"

        history.append({"epoch": ep, "train_loss": avg_loss,
                        "mae_T_val": mae_T, "mae_eps_val": mae_eps,
                        "lr": sch.get_last_lr()[0]})
        print(f"  Ep{ep:3d}/{cfg['epochs']} loss={avg_loss:.4f} "
              f"MAE_T={mae_T:.4f}K MAE_ε={mae_eps:.2e} "
              f"lr={sch.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s{star}")

    hist_path = Path(cfg["ckpt_dir"]) / f"baseline_{model_name}_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n  ✅ {model_name}  best MAE_T={best_mae_T:.4f} K → {ckpt_path}")
    return best_mae_T, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",       default="all",
                    choices=list(BASELINES) + ["all"])
    ap.add_argument("--epochs",      type=int,   default=30)
    ap.add_argument("--batch_size",  type=int,   default=256)
    ap.add_argument("--lr",          type=float, default=1e-3)
    default_data = sorted(Path("/root/dynoptic/data").glob("trained_data-*"))[-1] \
        if list(Path("/root/dynoptic/data").glob("trained_data-*")) \
        else "/root/dynoptic/data"
    ap.add_argument("--data", default=str(default_data))
    ap.add_argument("--ckpt_dir",    default="/root/dynoptic/checkpoints")
    ap.add_argument("--num_workers", type=int,   default=8)
    ap.add_argument("--window_size", type=int,   default=128)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU:    {torch.cuda.get_device_name(0)}")

    cfg = dict(data_path=args.data, batch_size=args.batch_size, lr=args.lr,
               epochs=args.epochs, ckpt_dir=args.ckpt_dir,
               num_workers=args.num_workers, window_size=args.window_size)

    models_to_run = list(BASELINES) if args.model == "all" else [args.model]
    summary = {}
    for name in models_to_run:
        best, _ = train_one(name, cfg, device)
        summary[name] = best

    print("\n" + "="*60 + "\n  SUMMARY\n" + "="*60)
    for n, v in summary.items():
        print(f"  {n:<18} best MAE_T_val = {v:.4f} K")

if __name__ == "__main__":
    main()
