"""FastAPI application for FBG-PhysNet inference.

I serve the trained dual-branch RWKV-7 checkpoint over HTTP.

Run:
    uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload

Or:
    python -m api.server
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .engine import InferenceEngine, SCENARIOS

engine: InferenceEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    print("Loading FBG-PhysNet model …")
    t0 = time.perf_counter()
    engine = InferenceEngine()
    elapsed = time.perf_counter() - t0
    q_flag = "Q-FiLM ✓" if engine.has_q_film() else "no Q-FiLM"
    print(
        f"Model loaded in {elapsed:.1f}s  device={engine.device}  "
        f"params={engine.total_parameters:,}  {q_flag}"
    )
    yield
    engine = None
    print("Model unloaded.")


app = FastAPI(
    title="FBG-PhysNet Inference API",
    description=(
        "FBG-PhysNet: single-fibre internal observability for Li-ion batteries.\n\n"
        "I decouple temperature ΔT(t) and strain ε(t) from one FBG wavelength "
        "shift Δλ(t), with Q-FiLM heat conditioning and ECTM physics constraints."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_engine() -> InferenceEngine:
    if engine is None:
        raise HTTPException(503, "Model not loaded yet.")
    return engine


# ── Schemas ─────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    parameters: int
    checkpoint: str
    checkpoint_epoch: int
    checkpoint_stage: int
    best_mae_T_val: Optional[float]
    input_window: int
    q_film: bool
    baselines_available: List[str]


class ModelInfoResponse(BaseModel):
    name: str
    architecture: str
    parameters: int
    input_window: int
    output_dim: int
    device: str
    fbg_lambda_B_nm: float
    fbg_K_epsilon: float
    fbg_K_T: float
    stages_trained: int
    best_epoch: int
    best_mae_T_val: Optional[float]
    q_film: bool
    norm_stats: dict


class PhysicsDetail(BaseModel):
    fbg_residual: List[float]
    T_baseline: List[float]
    epsilon_baseline: List[float]


class PredictRequest(BaseModel):
    delta_lambda: List[float]
    q_signal: Optional[List[float]] = None
    return_physics: bool = False


class PredictResponse(BaseModel):
    temperature: List[float]
    strain: List[float]
    sequence_length: int
    physics: Optional[PhysicsDetail] = None


class BatchPredictRequest(BaseModel):
    windows: List[List[float]]
    q_windows: Optional[List[List[float]]] = None
    return_physics: bool = False


class BaselineBatchPredictRequest(BaseModel):
    """Same window layout as /predict/batch, but routed to a baseline checkpoint."""

    model: str
    windows: List[List[float]]
    q_windows: Optional[List[List[float]]] = None


class BatchPredictResponse(BaseModel):
    results: List[PredictResponse]
    total_windows: int
    latency_ms: float


class StreamRequest(BaseModel):
    delta_lambda: float
    session_id: str = "default"


class StreamResponse(BaseModel):
    ready: bool
    buffer_length: int
    temperature: Optional[List[float]]
    strain: Optional[List[float]]


class SimulateRequest(BaseModel):
    scenario: str = "UDDS"
    n: int = 128
    seed: int = 42
    models: Optional[List[str]] = None


class CompareRequest(BaseModel):
    delta_lambda: List[float]
    q_signal: Optional[List[float]] = None
    models: Optional[List[str]] = None


# ── Health ──────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Model readiness probe — includes Q-FiLM status and available baselines."""
    eng = _get_engine()
    meta = eng.ckpt_meta
    return HealthResponse(
        status="ok",
        model_loaded=True,
        device=str(eng.device),
        parameters=eng.total_parameters,
        checkpoint=meta.get("checkpoint", "unknown"),
        checkpoint_epoch=meta.get("epoch", -1),
        checkpoint_stage=meta.get("stage", 3),
        best_mae_T_val=meta.get("best_mae_T_val"),
        input_window=eng.input_window,
        q_film=eng.has_q_film(),
        baselines_available=eng.available_baselines(),
    )


# ── Model info ──────────────────────────────────────────────────────────────

@app.get("/model", response_model=ModelInfoResponse, tags=["System"])
async def model_info():
    """Detailed model metadata."""
    eng = _get_engine()
    fbg  = eng.fbg_info
    meta = eng.ckpt_meta
    return ModelInfoResponse(
        name="FBG-PhysNet",
        architecture="Dual-Branch RWKV-7 + Q-FiLM + Cross-Gating + Physics-Informed Loss",
        parameters=eng.total_parameters,
        input_window=eng.input_window,
        output_dim=2,
        device=str(eng.device),
        fbg_lambda_B_nm=fbg["lambda_B_nm"],
        fbg_K_epsilon=fbg["K_epsilon"],
        fbg_K_T=fbg["K_T"],
        stages_trained=meta.get("stage", 3),
        best_epoch=meta.get("epoch", -1),
        best_mae_T_val=meta.get("best_mae_T_val"),
        q_film=eng.has_q_film(),
        norm_stats={k: {"mean": v[0], "std": v[1]} for k, v in eng.norm_stats.items()},
    )


@app.get("/models", tags=["System"])
async def list_models():
    """List FBG-PhysNet and available baseline checkpoints."""
    eng = _get_engine()
    baselines = eng.available_baselines()
    models = [
        {
            "id":          "FBG-PhysNet",
            "label":       "FBG-PhysNet (Q-FiLM)" if eng.has_q_film() else "FBG-PhysNet",
            "type":        "primary",
            "loaded":      True,
            "parameters":  eng.total_parameters,
            "q_film":      eng.has_q_film(),
        }
    ] + [
        {
            "id":         name,
            "label":      name,
            "type":       "baseline",
            "loaded":     False,
            "parameters": None,
            "q_film":     False,
        }
        for name in baselines
    ]
    return {"models": models, "scenarios": list(SCENARIOS.keys())}


# ── Single prediction ──────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict(req: PredictRequest):
    """Predict ΔT and Δε from a single FBG Δλ window.

    Optionally supply q_signal (volumetric heat [W/m³]) for Q-FiLM conditioning.
    Input: Δλ(t) in meters (physical units).
    Output: ΔT(t) in Kelvin, Δε(t) dimensionless.
    """
    eng = _get_engine()
    if len(req.delta_lambda) < 1:
        raise HTTPException(400, "delta_lambda must contain at least one sample.")
    if len(req.delta_lambda) > eng.input_window * 4:
        raise HTTPException(
            400,
            f"Sequence too long ({len(req.delta_lambda)}). "
            f"Max recommended: {eng.input_window}.",
        )
    try:
        result = eng.predict(
            req.delta_lambda,
            q_signal=req.q_signal,
            return_physics=req.return_physics,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    physics = None
    if result.get("physics"):
        p = result["physics"]
        physics = PhysicsDetail(
            fbg_residual=p["fbg_residual"],
            T_baseline=p["T_baseline"],
            epsilon_baseline=p["epsilon_baseline"],
        )
    return PredictResponse(
        temperature=result["temperature"],
        strain=result["strain"],
        sequence_length=result["sequence_length"],
        physics=physics,
    )


# ── Batch prediction ───────────────────────────────────────────────────────

@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
async def predict_batch(req: BatchPredictRequest):
    """Batch predict over multiple Δλ windows."""
    eng = _get_engine()
    if not req.windows:
        raise HTTPException(400, "windows must be a non-empty list.")
    if any(len(w) < 1 for w in req.windows):
        raise HTTPException(400, "each window in windows must be non-empty.")
    try:
        results, latency_ms = eng.predict_batch(
            req.windows,
            return_physics=req.return_physics,
            q_windows=req.q_windows,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    items = []
    for r in results:
        physics = None
        if r.get("physics"):
            p = r["physics"]
            physics = PhysicsDetail(
                fbg_residual=p["fbg_residual"],
                T_baseline=p["T_baseline"],
                epsilon_baseline=p["epsilon_baseline"],
            )
        items.append(PredictResponse(
            temperature=r["temperature"],
            strain=r["strain"],
            sequence_length=r["sequence_length"],
            physics=physics,
        ))
    return BatchPredictResponse(
        results=items,
        total_windows=len(items),
        latency_ms=round(latency_ms, 2),
    )


@app.post("/baselines/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
async def baseline_predict_batch(req: BaselineBatchPredictRequest):
    """Batch inference for a baseline (BiLSTM, Transformer, TCN, PINN-MLP).

    Use the same rolling-window list as ``/predict/batch`` so long drive-cycle
    sequences can be stitched client-side identically to FBG-PhysNet.
    """
    eng = _get_engine()
    available = eng.available_baselines()
    if req.model not in available:
        raise HTTPException(
            400,
            f"Unknown or unavailable baseline '{req.model}'. Available: {available}",
        )
    results, latency_ms = eng.predict_batch_baseline(
        req.model, req.windows, q_windows=req.q_windows
    )
    items = [
        PredictResponse(
            temperature=r["temperature"],
            strain=r["strain"],
            sequence_length=r["sequence_length"],
            physics=None,
        )
        for r in results
    ]
    return BatchPredictResponse(
        results=items,
        total_windows=len(items),
        latency_ms=round(latency_ms, 2),
    )


# ── Streaming mode ─────────────────────────────────────────────────────────

@app.post("/stream", response_model=StreamResponse, tags=["Streaming"])
async def stream_sample(req: StreamRequest):
    """Push one Δλ sample to a sliding window.

    Returns predictions once the window is full.
    Ideal for real-time FBG interrogator integration.
    """
    eng = _get_engine()
    result = eng.stream_sample(req.delta_lambda, session_id=req.session_id)
    return StreamResponse(**result)


@app.delete("/stream/{session_id}", tags=["Streaming"])
async def reset_stream(session_id: str):
    """Clear the streaming buffer for a session."""
    eng = _get_engine()
    eng.reset_stream(session_id)
    return {"status": "ok", "session_id": session_id}


# ── Simulation ─────────────────────────────────────────────────────────────

@app.post("/simulate", tags=["Simulation"])
async def simulate(req: SimulateRequest):
    """Generate a synthetic FBG scenario and run real model inference.

    Returns the simulated signal plus predictions from all requested models.
    Useful for dashboard demos and front-end integration tests.
    """
    eng = _get_engine()
    if req.scenario not in SCENARIOS:
        raise HTTPException(
            400, f"Unknown scenario '{req.scenario}'. "
                 f"Available: {list(SCENARIOS.keys())}"
        )
    if not (16 <= req.n <= 1024):
        raise HTTPException(400, "n must be between 16 and 1024.")

    result = eng.simulate(
        scenario=req.scenario,
        n=req.n,
        seed=req.seed,
        models=req.models,
    )
    return result


# ── Compare multiple models ────────────────────────────────────────────────

@app.post("/compare", tags=["Simulation"])
async def compare(req: CompareRequest):
    """Run the same input through FBG-PhysNet and all requested baselines.

    Returns predictions and per-model latency for side-by-side comparison.
    """
    eng = _get_engine()
    models = req.models or ["FBG-PhysNet"] + eng.available_baselines()

    predictions: dict = {}
    for mdl_name in models:
        t0 = time.perf_counter()
        if mdl_name in ("FBG-PhysNet", "DynOptic-RWKV", "DynOptic"):
            res = eng.predict(req.delta_lambda, q_signal=req.q_signal)
        else:
            res = eng.predict_baseline(mdl_name, req.delta_lambda, q_signal=req.q_signal)
        elapsed = (time.perf_counter() - t0) * 1000.0

        if res is not None:
            predictions[mdl_name] = {
                "temperature":  res["temperature"],
                "strain":       res["strain"],
                "latency_ms":   round(elapsed, 2),
            }

    return {
        "predictions":     predictions,
        "models_compared": list(predictions.keys()),
        "sequence_length": min(len(req.delta_lambda), eng.input_window),
        "input_length":    len(req.delta_lambda),
    }


# ── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
