# FBG-PhysNet Inference API

I expose the trained FBG-PhysNet checkpoint over FastAPI so reviewers can run
windowed ΔT / ε inference without a frontend.

## Start

```bash
# from repository root
pip install -r requirements.txt
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

Interactive docs: http://localhost:8000/docs

## Endpoints I provide

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, parameter count, checkpoint metadata |
| GET | `/model` | Architecture summary |
| GET | `/models` | FBG-PhysNet + available baselines |
| POST | `/simulate` | Synthetic FBG window for a named scenario |
| POST | `/predict` | Predict ΔT and ε from `delta_lambda` |
| POST | `/predict/batch` | Batched windows |
| POST | `/compare` | Same window through FBG-PhysNet and baselines |
| POST | `/stream` | Streaming session helpers |

## Python client

```python
from api.client import DynOpticClient  # legacy class name

client = DynOpticClient("http://localhost:8000")
print(client.health())

# local in-process engine (no HTTP)
client = DynOpticClient.local()
```

Checkpoint default: `checkpoints/stage3_q_best.pt` with `config.yaml`.
