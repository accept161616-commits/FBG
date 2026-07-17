"""Python client for the FBG-PhysNet inference API.

I kept the class name DynOpticClient so existing scripts continue to work:

    from api.client import DynOpticClient
    client = DynOpticClient("http://localhost:8000")
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Union

import numpy as np


class DynOpticClient:
    """Unified client: HTTP or local inference."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self._base_url = base_url.rstrip("/")
        self._engine = None
        self._session = None

    @classmethod
    def local(
        cls,
        config_path: str | None = None,
        checkpoint_path: str | None = None,
        norm_stats_path: str | None = None,
        device: str | None = None,
    ) -> "DynOpticClient":
        """Create a client that runs inference locally (no HTTP server)."""
        from .engine import InferenceEngine

        obj = cls.__new__(cls)
        obj._base_url = None
        obj._session = None
        obj._engine = InferenceEngine(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            norm_stats_path=norm_stats_path,
            device=device,
        )
        return obj

    @property
    def is_local(self) -> bool:
        return self._engine is not None

    # ── HTTP helpers ────────────────────────────────────────────────────────

    def _post(self, path: str, payload: dict) -> dict:
        import urllib.request
        url = f"{self._base_url}{path}"
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            url, data=data,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read())

    def _get(self, path: str) -> dict:
        import urllib.request
        url = f"{self._base_url}{path}"
        with urllib.request.urlopen(url) as resp:
            return json.loads(resp.read())

    # ── Public API ──────────────────────────────────────────────────────────

    def health(self) -> dict:
        if self.is_local:
            eng = self._engine
            meta = eng.ckpt_meta
            return {
                "status": "ok",
                "model_loaded": True,
                "device": str(eng.device),
                "parameters": eng.total_parameters,
                "checkpoint_epoch": meta.get("epoch", -1),
                "checkpoint_stage": meta.get("stage", 3),
                "input_window": eng.input_window,
            }
        return self._get("/health")

    def model_info(self) -> dict:
        if self.is_local:
            eng = self._engine
            fbg = eng.fbg_info
            meta = eng.ckpt_meta
            return {
                "name": "FBG-PhysNet",
                "parameters": eng.total_parameters,
                "input_window": eng.input_window,
                "device": str(eng.device),
                "fbg_lambda_B_nm": fbg["lambda_B_nm"],
                "fbg_K_epsilon": fbg["K_epsilon"],
                "fbg_K_T": fbg["K_T"],
                "stages_trained": meta.get("stage", 3),
                "best_epoch": meta.get("epoch", -1),
            }
        return self._get("/model")

    def predict(
        self,
        delta_lambda: Union[List[float], np.ndarray],
        return_physics: bool = False,
        q_signal: Optional[Union[List[float], np.ndarray]] = None,
    ) -> dict:
        """Predict ΔT and Δε from Δλ(t) in meters (optional Q for Q-FiLM)."""
        if isinstance(delta_lambda, np.ndarray):
            delta_lambda = delta_lambda.flatten().tolist()
        if isinstance(q_signal, np.ndarray):
            q_signal = q_signal.flatten().tolist()
        if self.is_local:
            return self._engine.predict(
                delta_lambda, q_signal=q_signal, return_physics=return_physics,
            )
        payload = {
            "delta_lambda": delta_lambda,
            "return_physics": return_physics,
        }
        if q_signal is not None:
            payload["q_signal"] = q_signal
        return self._post("/predict", payload)

    def predict_batch(
        self,
        windows: List[Union[List[float], np.ndarray]],
        return_physics: bool = False,
        q_windows: Optional[List[Union[List[float], np.ndarray]]] = None,
    ) -> dict:
        """Batch predict over multiple Δλ windows."""
        clean = []
        for w in windows:
            if isinstance(w, np.ndarray):
                w = w.flatten().tolist()
            clean.append(w)
        clean_q = None
        if q_windows is not None:
            clean_q = []
            for w in q_windows:
                if isinstance(w, np.ndarray):
                    w = w.flatten().tolist()
                clean_q.append(w)
        if self.is_local:
            results, latency_ms = self._engine.predict_batch(
                clean, return_physics=return_physics, q_windows=clean_q,
            )
            return {
                "results": results,
                "total_windows": len(results),
                "latency_ms": round(latency_ms, 2),
            }
        payload = {
            "windows": clean,
            "return_physics": return_physics,
        }
        if clean_q is not None:
            payload["q_windows"] = clean_q
        return self._post("/predict/batch", payload)

    def stream(self, value: float, session_id: str = "default") -> dict:
        """Push one Δλ sample (streaming mode)."""
        if self.is_local:
            return self._engine.stream_sample(value, session_id=session_id)
        return self._post("/stream", {
            "delta_lambda": value,
            "session_id": session_id,
        })

    def reset_stream(self, session_id: str = "default") -> None:
        if self.is_local:
            self._engine.reset_stream(session_id)
        else:
            import urllib.request
            url = f"{self._base_url}/stream/{session_id}"
            req = urllib.request.Request(url, method="DELETE")
            urllib.request.urlopen(req)
