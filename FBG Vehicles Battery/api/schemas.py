"""Pydantic request and response schemas for the FBG-PhysNet inference API."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


# ── Request models ──────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """Single-window FBG inference request.

    Accepts a 1-D time-series of FBG wavelength shift (Δλ) in *meters*
    and returns predicted temperature change (ΔT) and strain (Δε).
    """
    delta_lambda: List[float] = Field(
        ...,
        min_length=2,
        description="FBG wavelength shift time-series Δλ(t) in meters.  "
                    "Length should be ≤ model input_window (128).",
    )
    return_physics: bool = Field(
        False,
        description="If true, also return FBG consistency residual and "
                    "physics-baseline decomposition.",
    )


class BatchPredictRequest(BaseModel):
    """Batch inference over multiple windows."""
    windows: List[List[float]] = Field(
        ...,
        min_length=1,
        description="List of Δλ(t) time-series, each in meters.",
    )
    return_physics: bool = False


class StreamRequest(BaseModel):
    """Streaming mode: send one new Δλ sample at a time.

    The server maintains a sliding window internally and returns
    predictions once the window is full.
    """
    delta_lambda: float = Field(
        ..., description="Single Δλ value in meters."
    )
    session_id: str = Field(
        "default",
        description="Session identifier for multi-client streaming.",
    )


# ── Response models ─────────────────────────────────────────────────────────

class PhysicsDetail(BaseModel):
    fbg_residual: List[float] = Field(
        description="FBG consistency residual Δλ/λ_B − K_ε·ε̂ − K_T·T̂"
    )
    T_baseline: List[float] = Field(
        description="Physics low-pass baseline for temperature [K]"
    )
    epsilon_baseline: List[float] = Field(
        description="Physics high-pass baseline for strain"
    )


class PredictResponse(BaseModel):
    temperature: List[float] = Field(
        description="Predicted ΔT(t) [K] (temperature change from ambient)"
    )
    strain: List[float] = Field(
        description="Predicted Δε(t) [dimensionless]"
    )
    sequence_length: int
    physics: Optional[PhysicsDetail] = None


class BatchPredictResponse(BaseModel):
    results: List[PredictResponse]
    total_windows: int
    latency_ms: float


class StreamResponse(BaseModel):
    ready: bool = Field(
        description="True when the sliding window is full and predictions are available."
    )
    buffer_length: int
    temperature: Optional[List[float]] = None
    strain: Optional[List[float]] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    parameters: int
    checkpoint_epoch: int
    checkpoint_stage: int
    best_mae_T_val: Optional[float] = None
    input_window: int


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
    best_mae_T_val: Optional[float] = None
    norm_stats: dict
