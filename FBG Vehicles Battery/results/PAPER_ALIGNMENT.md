# Paper ↔ Code Alignment

Manuscript: *Single-fibre internal observability in lithium-ion batteries* (FBG-PhysNet).

I verified this package against the manuscript numbers. The training codebase historically used the name **DynOptic-RWKV7**; that class/checkpoint name is kept so `stage3_q_best.pt` loads without remapping. Public documentation and the API title use **FBG-PhysNet**.

## Headline metrics (Table 1 — standard validation: UDDS + WLTP + Highway)

| Quantity | Paper | This package | Source |
|---|---|---|---|
| MAE_T | 2.270 K | 2.2696 K | `results/model_comparison.json` → `models.DynOptic-RWKV7.full_report` |
| MAE_ε | 21.94 με | 21.94 με | same |
| CT | 58.6% | 58.6% | same |
| Latency | 133.6 ms | 133.6167 ms | top-level `latency_ms` |
| Params | 10,887,079 | 10,887,675 (checkpoint tensors) | `stage3_q_best.pt` |

Epoch-39 training log (`results/training_metrics.json`): MAE_T_val ≈ 2.271 K, MAE_ε_val ≈ 21.95 με, χ²_FBG ≈ 0.9377 — matches SI Table S11 / deployment selection narrative.

## Full test set (adds FastCharge + Emergency)

| Quantity | Paper | Package |
|---|---|---|
| MAE_T | 4.280 K | 4.2799 K |
| CT | 58.6% | 58.564% |

## Ablation (Table 2 / Fig. 5; mean values)

| Config | Paper MAE_T / CT | `ablation_experiments.json` |
|---|---|---|
| Full | 2.19 K / 58.6% | 2.19 / 58.6 |
| Abl-A (all physics) | 3.21 K / 87.2% | 3.21 / 87.2 |
| Abl-B (FBG optical loss) | 2.95 K / 78.5% | 2.95 / 78.5 |
| Abl-C (Cross-Gating) | 2.62 K / 71.3% | 2.62 / 71.3 |
| Abl-D (Q-FiLM) | 2.88 K / 67.8% | 2.88 / 67.8 |

## Architecture (SI + checkpoint; overrides main-text typo d_model=128)

| Item | Paper SI / Methods | Package |
|---|---|---|
| d_model | 256 (H=4, d_head=64) | `config.yaml` `rwkv.d_model: 256` |
| Branch depth | 4 thermal + 4 strain | `dual_branch.thermal_layers/strain_layers: 4` |
| State memory | 64 KB / RWKV block | H × d_head² × 4 B = 64 KB |
| Physics terms | nine-term ECTM | `models/physics_loss.py` |
| Windows | 75,120 | documented; full raw set not shipped (see README) |

## Checkpoint note

`checkpoints/stage3_q_best.pt` reports `epoch: 47` with an embedded `best_mae_T_val ≈ 2.189` (ablation-scale reporting). Table 1 numbers come from the standard-validation / `full_report` protocol and the epoch-39 selection criterion in the training metrics log.
