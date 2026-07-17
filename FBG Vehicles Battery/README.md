# FBG-PhysNet

**Single-fibre internal observability in lithium-ion batteries**

I release this repository as the companion code for our Nature Communications manuscript. FBG-PhysNet reconstructs internal temperature ΔT and mechanical strain ε from a single embedded fibre Bragg grating (FBG) wavelength-shift stream, under electrochemical–thermal–mechanical (ECTM) constraints.

We keep the historical PyTorch class name `DynOpticRWKV` and checkpoint keys so published weights load unchanged. Everywhere else in this package I use the paper name **FBG-PhysNet**.

## What this package contains

| Path | Role |
|---|---|
| `models/` | FBG-PhysNet modules (RWKV-7 dual branch, Q-FiLM, Cross-Gating, nine-term physics loss, FBG optics) |
| `baselines/` | BiLSTM, Transformer, TCN, PINN-MLP training and evaluation |
| `api/` | FastAPI inference server (no frontend UI) |
| `checkpoints/` | `stage3_q_best.pt` (~10.9 M params) and baseline weights |
| `results/` | Table 1 / Table 2 metrics JSON aligned to the manuscript |
| `data/sample/` | Two short NPZ windows for API demos (not the full 75,120-window corpus) |
| `train.py`, `evaluate.py`, `config.yaml` | Three-stage training and evaluation entry points |

I deliberately omit the Streamlit dashboard. Reviewers only need the API and the model source.

## Paper results (source of truth)

Standard validation (UDDS + WLTP + Highway):

- MAE_T = **2.270 K**
- MAE_ε = **21.94 με**
- Cross-talk CT = **58.6%**
- Per-block RWKV state = **64 KB**
- Parameters ≈ **10.9 M**

Full test set (adds 2C FastCharge + emergency braking): MAE_T = **4.280 K**, CT remains **58.6%**.

See [`results/PAPER_ALIGNMENT.md`](results/PAPER_ALIGNMENT.md) for the file-level cross-check I performed against the manuscript.

Architecture as trained and shipped: **d_model = 256**, H = 4, d_head = 64, 4 thermal + 4 strain RWKV-7 layers, Q-FiLM, Cross-Gating, nine physics terms. (If the main text mentions d_model = 128, treat the SI / this checkpoint as authoritative.)

## Environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

I developed and evaluated inference on Apple MPS and NVIDIA GPUs; CPU works for short demos.

## Inference API

From the repository root:

```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/docs` for the interactive schema.

Useful endpoints:

- `GET /health` — load status, parameter count, checkpoint metadata
- `GET /model` — architecture summary
- `POST /simulate` — synthetic FBG window for a named drive scenario
- `POST /predict` — ΔT / ε from `delta_lambda` (optional `q_signal`)
- `POST /compare` — FBG-PhysNet vs requested baselines on the same window

Example:

```bash
curl -s http://localhost:8000/health | python -m json.tool
```

Python client (optional):

```python
from api.client import DynOpticClient  # legacy class name

client = DynOpticClient("http://localhost:8000")
print(client.health())
```

## Training (reproduction)

I trained FBG-PhysNet in three stages (data → FBG+PDE → full nine-term ECTM) for 47 Stage-3 epochs on one NVIDIA H800. The packaged checkpoint is `checkpoints/stage3_q_best.pt`.

```bash
python evaluate.py   # smoke-loads stage3_q_best.pt when full HIL modules are absent
# Full retraining needs the Optical Energy data/ modules + NPZ corpus:
# python train.py --config config.yaml
```

Full raw HIL windows (~6.5 GB, 75,120 windows after subsampling) and the `data.dataset` / `data.fbg_signal_generator` modules are **not** in this GitHub tree. Manifests under `data/sample/` describe the canonical split.

## Inference loading note

The API loads `model_state` (weights **and** Fourier embedding buffers). Loading bare `ema_state` alone would drop the RFF `B` matrices and randomise features on every restart — I fixed that in `api/engine.py`.

Large `.pt` files should use Git LFS (see `.gitattributes`).

## Physical constants (Methods / SI)

| Symbol | Value | Role |
|---|---|---|
| λ_B | 1550 nm | Bragg wavelength |
| K_ε | 0.780 | Strain sensitivity |
| K_T | 7.22×10⁻⁶ K⁻¹ | Temperature sensitivity |
| ρC_p | 2.50×10⁶ J m⁻³ K⁻¹ | Volumetric heat capacity |
| h | 10.0 W m⁻² K⁻¹ | Convection |
| A_s/V | 230 m⁻¹ | Surface-to-volume |
| α_CTE | 1.0×10⁻⁵ K⁻¹ | Thermal expansion |
| ε̇_max | 6.0×10⁻⁴ s⁻¹ | Strain-rate bound |
| ε_yield | 0.02 | Yield strain |

## Citation

If you use this code, please cite our manuscript:

> KO, N. et al. Single-fibre internal observability in lithium-ion batteries.

Corresponding author: changyuan.yu@polyu.edu.hk

## License

Research use accompanying the manuscript submission. Contact the corresponding author for redistribution beyond review.
