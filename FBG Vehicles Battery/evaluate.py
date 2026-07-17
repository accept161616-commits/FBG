"""FBG-PhysNet evaluation entry point.

I load the published Stage-3 checkpoint and report MAE_T / MAE_ε when the full
HIL data modules are available. In this GitHub sample tree those modules are
not shipped, so I fall back to a checkpoint + API smoke check.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from models.dynoptic_rwkv import DynOpticRWKV


def _smoke_checkpoint(device: torch.device) -> None:
    model = DynOpticRWKV.from_config("config.yaml").to(device)
    ckpt_path = "checkpoints/stage3_q_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state") or ckpt.get("ema_state")
    missing, _ = model.load_state_dict(state, strict=False)
    fourier_missing = [k for k in missing if "fourier" in k and k.endswith(".B")]
    if fourier_missing:
        raise RuntimeError(f"Missing Fourier buffers: {fourier_missing}")
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Loaded {ckpt_path}")
    print(f"  Device: {device}")
    print(f"  Parameters: {n_params:,}")
    print(f"  Checkpoint epoch: {ckpt.get('epoch')}  best_mae_T_val: {ckpt.get('best_mae_T_val')}")

    x = torch.zeros(1, 128, 1, device=device)
    q = torch.zeros(1, 128, 1, device=device)
    with torch.no_grad():
        out = model(x, q=q)
    print(f"  Smoke forward OK  T_hat={tuple(out['T_hat'].shape)}  eps={tuple(out['epsilon_hat'].shape)}")


def _full_eval(device: torch.device) -> None:
    from data.dataset import create_dataloaders, split_dataset
    from data.fbg_signal_generator import FBGSignalGenerator

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    model = DynOpticRWKV.from_config("config.yaml").to(device)
    ckpt = torch.load("checkpoints/stage3_q_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state") or ckpt.get("ema_state"), strict=False)
    model.eval()

    print("  Generating evaluation windows…")
    gen = FBGSignalGenerator()
    samples = gen.generate_dataset(
        all_cycles=["UDDS", "WLTP", "highway_overtake", "emergency_braking"],
        num_repeats=5,
        dt=0.05,
        soc0_range=(0.2, 0.9),
    )
    train_ds, val_ds, test_ds = split_dataset(
        samples, train_frac=0.7, val_frac=0.15, window_size=64, stride=32,
    )
    _, _, test_loader = create_dataloaders(
        train_ds, val_ds, test_ds, batch_size=32, num_workers=0,
    )
    T_mean, T_std = train_ds.norm_stats["T_true"]
    eps_mean, eps_std = train_ds.norm_stats["epsilon_true"]

    all_T_pred, all_T_true = [], []
    all_eps_pred, all_eps_true = [], []
    latencies = []
    with torch.no_grad():
        for batch in test_loader:
            dl = batch["delta_lambda"].to(device)
            t0 = time.time()
            out = model(dl)
            if device.type == "mps":
                torch.mps.synchronize()
            latencies.append((time.time() - t0) * 1000)
            all_T_pred.append(out["T_hat"].cpu() * T_std + T_mean)
            all_T_true.append(batch["T_true"].cpu() * T_std + T_mean)
            all_eps_pred.append(out["epsilon_hat"].cpu() * eps_std + eps_mean)
            all_eps_true.append(batch["epsilon_true"].cpu() * eps_std + eps_mean)

    T_pred = torch.cat(all_T_pred)
    T_true = torch.cat(all_T_true)
    eps_pred = torch.cat(all_eps_pred)
    eps_true = torch.cat(all_eps_true)
    mae_T = (T_pred - T_true).abs().mean().item()
    mae_eps = (eps_pred - eps_true).abs().mean().item()
    print(f"  MAE_T={mae_T:.4f} K  MAE_eps={mae_eps:.2e}")
    print(f"  Avg latency={np.mean(latencies):.2f} ms/batch")
    yield_limit = config["loss"]["epsilon_yield"]
    print(f"  Max |eps|={eps_pred.abs().max().item():.2e}  yield={yield_limit}")


def main() -> None:
    sep = "=" * 70
    print(f"\n{sep}\n  FBG-PhysNet EVALUATION\n{sep}")
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    try:
        import data.dataset  # noqa: F401
        import data.fbg_signal_generator  # noqa: F401
        _full_eval(device)
    except ImportError:
        print("  Full HIL data modules not shipped — running checkpoint smoke check.")
        _smoke_checkpoint(device)

    print(f"\n{sep}\n  EVALUATION COMPLETE\n{sep}\n")


if __name__ == "__main__":
    main()
