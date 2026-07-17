# Bug audit (2026-07-17)

I audited this package while wiring it to the Optical Energy Streamlit dashboard.

## Fixed in this tree

| Severity | Issue | Fix |
|---|---|---|
| Critical | `InferenceEngine` preferred incomplete `ema_state` and dropped Fourier `B` buffers | Prefer `model_state`; refuse to serve if Fourier buffers missing |
| High | `/predict/batch` ignored `q_windows` (Q-FiLM unused in batch) | Pass `q_windows` into `predict()` |
| High | Empty `delta_lambda` → IndexError 500 | HTTP 400 validation |
| High | `api/client.py` never sent `q_signal` | Optional `q_signal` / `q_windows` on client |
| High | `evaluate.py` pointed at missing `dynoptic_rwkv_final.pt` + hard-imported missing `data.*` | Use `stage3_q_best.pt`; smoke path when data modules absent |
| Medium | `/compare` reported `sequence_length` as raw input length after truncate-to-128 | Report effective vs input length |

Also mirrored the critical EMA/buffer load fix into `Optical Energy/api/engine.py`.

## Known limitations (not fixed here)

- `train.py` still requires the full Optical Energy `data/` package and NPZ corpus (by design for this sample release).
- `baselines/evaluate_all.py` still has legacy absolute paths / `use_rwkv7=False` defaults — not on the dashboard path.
- Single `/predict` truncates windows longer than 128; dashboards should use `/predict/batch` rolling windows (Vehicle Intelligence already does).

## Dashboard integration result

Verified API on `:8000` + Optical Energy Streamlit on `:8501`:

- Sidebar shows **API Online**
- API Status page reports **10,887,595** parameters
- Vehicle Intelligence **Run Physics + Query API** returns **DynOptic-RWKV API** (not physics fallback), with live ΔT̂ / Δε̂ charts
