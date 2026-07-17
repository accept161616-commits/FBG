"""Run the four architectural ablations reported in the manuscript (Abl-A…D)."""

import subprocess, sys, os, time, json, re, shutil
from pathlib import Path
import yaml

BASE_DIR = Path("/root/dynoptic")
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR  = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

# ── Load base config ────────────────────────────────────────────────
def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)

def save_yaml(data, path):
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)

base_cfg_path = BASE_DIR / "config_stage3_full.yaml"
base_cfg      = load_yaml(base_cfg_path)

EPOCHS = 30   # each ablation trains for 30 epochs (fast but sufficient)
DATA_PATH = str(sorted(Path("/root/dynoptic/data").glob("trained_data-*"))[-1])

# ══════════════════════════════════════════════════════════════════════
# Build 4 ablation configs
# ══════════════════════════════════════════════════════════════════════
import copy

def make_cfg(base, overrides_fn, name):
    cfg = copy.deepcopy(base)
    cfg = overrides_fn(cfg)
    # Set epochs to EPOCHS for all stages, force data path
    for stage_key in ["stage1", "stage2", "stage3"]:
        if stage_key in cfg.get("training", {}):
            cfg["training"][stage_key]["epochs"] = EPOCHS
    if "training" in cfg:
        cfg["training"]["stage3"]["epochs"] = EPOCHS
    if "data" in cfg:
        cfg["data"]["npz_path"] = DATA_PATH
    path = BASE_DIR / f"config_ablation_{name}.yaml"
    save_yaml(cfg, path)
    return path

# ─ A: No Cross-Gating ─────────────────────────────────────────────
def ablation_A(cfg):
    if "model" not in cfg: cfg["model"] = {}
    cfg["model"]["cross_gate_layers"] = 0   # disables cross-gating
    return cfg

# ─ B: No Physics Loss ─────────────────────────────────────────────
def ablation_B(cfg):
    physics_keys = [
        "lambda_pde_thermal", "lambda_strain_rate_bound",
        "lambda_fbg_consistency", "lambda_energy_conservation",
        "lambda_smoothness", "lambda_soc_feasibility",
        "lambda_yield_strain",
    ]
    for k in physics_keys:
        if k in cfg: cfg[k] = 0.0
    # also zero out physics_scale in stage configs
    for sc in cfg.get("training", {}).get("physics_scale", {}).values() if \
              isinstance(cfg.get("training",{}).get("physics_scale"), dict) else []:
        pass
    if "training" in cfg:
        for stage in ["stage1","stage2","stage3"]:
            sc = cfg["training"].get(stage, {}).get("physics_scale", {})
            for k in sc:
                sc[k] = 0.0
    return cfg

# ─ C: No Strain-Rate Penalty ──────────────────────────────────────
def ablation_C(cfg):
    cfg["lambda_strain_rate_bound"] = 0.0
    cfg["lambda_yield_strain"]      = 0.0
    return cfg

# ─ D: Single-Stage (no curriculum) ────────────────────────────────
def ablation_D(cfg):
    # Only 1 stage (stage3), no loading from stage2
    cfg["training"]["stage1"]["epochs"] = 0
    cfg["training"]["stage2"]["epochs"] = 0
    cfg["training"]["stage3"]["epochs"] = EPOCHS
    return cfg

ablations = [
    ("A_NoCrossGating",  ablation_A, "A", "--stage 3 --resume checkpoints/stage2_best.pt"),
    ("B_NoPhysics",      ablation_B, "B", "--stage 3 --resume checkpoints/stage2_best.pt"),
    ("C_NoStrainRate",   ablation_C, "C", "--stage 3 --resume checkpoints/stage2_best.pt"),
    ("D_SingleStage",    ablation_D, "D", "--stage 3"),  # no resume = fresh init
]

cfg_paths = {}
for name, fn, letter, _ in ablations:
    p = make_cfg(base_cfg, fn, name)
    cfg_paths[name] = p
    print(f"  Config created: {p.name}")

# ══════════════════════════════════════════════════════════════════════
# Launch ablations sequentially
# ══════════════════════════════════════════════════════════════════════
results = {}

for name, fn, letter, args in ablations:
    print(f"\n{'='*60}")
    print(f"  ABLATION {letter}: {name}")
    print(f"{'='*60}")

    log_path  = LOG_DIR / f"ablation_{name}.log"
    ckpt_name = f"ablation_{name}_best.pt"

    cmd = (
        f"python3 train.py "
        f"--config config_ablation_{name}.yaml "
        f"{args} "
        f"--output-prefix ablation_{name} "
        f"2>&1 | tee {log_path}"
    )
    print(f"  CMD: {cmd[:80]}...")
    print(f"  LOG: {log_path}")

    t0 = time.time()
    ret = subprocess.run(cmd, shell=True, cwd=BASE_DIR)
    elapsed = time.time() - t0

    # Parse results from log
    mae_T = mae_eps = ct = None
    if log_path.exists():
        for line in open(log_path):
            if "MAE_T:" in line and "val=" in line:
                try:
                    v = float(line.split("val=")[1].split()[0].rstrip(",│"))
                    mae_T = v
                except: pass
            if "MAE_ε:" in line and "val=" in line:
                try:
                    v = float(line.split("val=")[1].strip().rstrip(",│"))
                    mae_eps = v
                except: pass

    results[f"Ablation_{letter}_{name}"] = {
        "mae_T_K": mae_T, "mae_eps_ue": mae_eps * 1e6 if mae_eps else None,
        "elapsed_min": round(elapsed/60, 1),
        "log": str(log_path),
    }
    print(f"  Done in {elapsed/60:.1f} min | MAE_T={mae_T} | MAE_ε={mae_eps}")

# Save results
out = CKPT_DIR / "ablation_results.json"
with open(out, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved: {out}")
print(json.dumps(results, indent=2))
