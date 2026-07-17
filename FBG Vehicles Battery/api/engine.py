"""Inference engine for FBG-PhysNet.

I load the published checkpoint and run windowed ΔT / ε predictions.
This module has no FastAPI imports so I can also use it as a plain library.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

import sys

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from models.dynoptic_rwkv import DynOpticRWKV  # noqa: E402


_BASELINE_CLASSES: Dict[str, type] = {}

try:
    from baselines.models_q import (
        BiLSTMBaseline,
        TransformerBaseline,
        TCNBaseline,
        PINNMLPBaseline,
    )
    _BASELINE_CLASSES = {
        "BiLSTM": BiLSTMBaseline,
        "Transformer": TransformerBaseline,
        "TCN": TCNBaseline,
        "PINN-MLP": PINNMLPBaseline,
    }
except ImportError:
    pass


_LAMBDA_B = 1550e-9
_K_EPS = 0.78
_K_T = 7.22e-6
_NOISE_STD = 2e-12

SCENARIOS = {
    "UDDS": dict(label="UDDS Drive Cycle", I_max=100, I_freq=0.5, t_max=128),
    "highway_overtake": dict(label="Highway Overtake", I_max=200, I_freq=0.1, t_max=128),
    "emergency_braking": dict(label="Emergency Braking", I_max=-250, I_freq=0.2, t_max=128),
    "cc_charge": dict(label="CC Charge 1C", I_max=-50, I_freq=0.0, t_max=128),
    "pulse": dict(label="Pulse Discharge", I_max=150, I_freq=0.8, t_max=128),
}


def simulate_fbg_signal(
    scenario: str = "UDDS",
    n: int = 128,
    seed: int = 42,
    sampling_rate: float = 100.0,
) -> Dict[str, List[float]]:
    """Generate synthetic FBG signal for dashboard /simulate demos."""
    rng = np.random.default_rng(seed)
    cfg = SCENARIOS.get(scenario, SCENARIOS["UDDS"])
    t = np.arange(n) / sampling_rate
    I_max, I_freq = cfg["I_max"], cfg["I_freq"]

    if scenario == "highway_overtake":
        I = I_max * np.sin(np.pi / 2 * np.clip(t / 5, 0, 1)) * np.exp(-0.03 * t)
    elif scenario == "emergency_braking":
        I = np.where(t < 2, 25.0, I_max * np.exp(-(t - 2) / 1.0))
    elif scenario == "cc_charge":
        I = np.full(n, -50.0) + rng.normal(0, 1, n)
    elif scenario == "pulse":
        I = np.where((t % 0.5) < 0.25, I_max, -I_max / 2)
    else:
        I = (
            I_max * np.sin(I_freq * 2 * np.pi * t)
            + 0.5 * I_max * np.sin(1.2 * 2 * np.pi * t)
            + 0.1 * I_max * rng.normal(0, 1, n)
        )

    R_int = 0.02
    dt = 1.0 / sampling_rate
    T_true = np.zeros(n)
    tau = 60.0
    for i in range(1, n):
        q_joule = I[i - 1] ** 2 * R_int
        T_true[i] = T_true[i - 1] + dt * (q_joule / 100.0 - T_true[i - 1] / tau)

    epsilon_true = np.zeros(n)
    for i in range(1, n):
        d_soc = -I[i - 1] * dt / 3600.0 / 50.0
        epsilon_true[i] = epsilon_true[i - 1] + 0.05 * d_soc + 10e-6 * T_true[i] * dt

    cell_vol = 0.01 * 0.1 * 0.2
    Q = I ** 2 * R_int / cell_vol
    dl = _LAMBDA_B * (_K_EPS * epsilon_true + _K_T * T_true) + rng.normal(0, _NOISE_STD, n)

    return {
        "t": t.tolist(),
        "delta_lambda": dl.tolist(),
        "Q": Q.tolist(),
        "T_true": T_true.tolist(),
        "epsilon_true": epsilon_true.tolist(),
        "current": I.tolist(),
    }


class InferenceEngine:
    """I wrap checkpoint loading, normalisation and windowed inference."""

    def __init__(
        self,
        config_path: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        norm_stats_path: Optional[str] = None,
        device: Optional[str] = None,
        use_q_checkpoint: bool = True,
    ):
        root = _PROJECT_ROOT
        self.config_path = Path(config_path or root / "config.yaml")
        self.norm_stats_path = Path(norm_stats_path or root / "checkpoints" / "norm_stats.json")

        q_ckpt = root / "checkpoints" / "stage3_q_best.pt"
        default_ckpt = root / "checkpoints" / "stage3_best.pt"
        if checkpoint_path:
            self.checkpoint_path = Path(checkpoint_path)
        elif use_q_checkpoint and q_ckpt.exists():
            self.checkpoint_path = q_ckpt
        else:
            self.checkpoint_path = default_ckpt

        with open(self.config_path) as f:
            self.config = yaml.safe_load(f)

        self.input_window: int = self.config.get("model", {}).get("input_window", 128)

        if device is None:
            device = self.config.get("device", "auto")
        self.device = self._resolve_device(device)

        self.model: DynOpticRWKV = self._load_model()
        self.norm_stats: Dict[str, Tuple[float, float]] = self._load_norm_stats()
        self.model.set_norm_stats(self.norm_stats)

        self.ckpt_meta: dict = self._ckpt_meta
        self._stream_buffers: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self.input_window)
        )
        self._baseline_cache: Dict[str, torch.nn.Module] = {}

    @staticmethod
    def _resolve_device(device_str: str) -> torch.device:
        if device_str == "auto":
            if torch.backends.mps.is_available():
                return torch.device("mps")
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        return torch.device(device_str)

    def _load_model(self) -> DynOpticRWKV:
        model = DynOpticRWKV.from_config(str(self.config_path))
        ckpt = torch.load(str(self.checkpoint_path), map_location=self.device, weights_only=False)
        self._ckpt_meta = {
            "stage": ckpt.get("stage", 3),
            "epoch": ckpt.get("epoch", -1),
            "best_mae_T_val": ckpt.get("best_mae_T_val"),
            "checkpoint": str(self.checkpoint_path.name),
        }

        # Prefer model_state: it includes non-trainable buffers (Fourier B, FBG
        # constants). ema_state alone omits those buffers and would leave a
        # freshly randomised RFF basis on every process start.
        state = ckpt.get("model_state") or ckpt.get("ema_state")
        if state is None:
            raise RuntimeError(f"No model_state/ema_state in {self.checkpoint_path}")
        missing, unexpected = model.load_state_dict(state, strict=False)
        fourier_missing = [k for k in missing if "fourier" in k and k.endswith(".B")]
        if fourier_missing:
            raise RuntimeError(
                "Checkpoint is missing Fourier embedding buffers "
                f"{fourier_missing}. Refusing to serve randomised features."
            )
        model.to(self.device)
        model.eval()
        return model

    def _load_norm_stats(self) -> Dict[str, Tuple[float, float]]:
        with open(self.norm_stats_path) as f:
            raw = json.load(f)
        return {k: (v["mean"], v["std"]) for k, v in raw.items()}

    # ── public helpers ──────────────────────────────────────────────────────

    @property
    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @property
    def fbg_info(self) -> dict:
        fbg = self.model.fbg
        return {
            "lambda_B_nm": fbg.lambda_B.item() * 1e9,
            "K_epsilon": fbg.K_epsilon.item(),
            "K_T": fbg.K_T.item(),
        }

    def has_q_film(self) -> bool:
        return hasattr(self.model.backbone, "q_film")

    @staticmethod
    def _detect_baseline_input_dim(state: dict, name: str) -> int:
        probe = {
            "BiLSTM": ("lstm.weight_ih_l0", 1),
            "Transformer": ("input_proj.weight", 1),
            "TCN": ("network.0.conv1.weight", 1),
            "PINN-MLP": ("backbone.0.weight", 1),
        }
        entry = probe.get(name)
        if entry:
            key, dim_idx = entry
            if key in state:
                return int(state[key].shape[dim_idx])
        return 1

    def _get_baseline(self, name: str) -> Optional[torch.nn.Module]:
        if name in self._baseline_cache:
            return self._baseline_cache[name]
        cls = _BASELINE_CLASSES.get(name)
        if cls is None:
            return None
        ckpt_path = _PROJECT_ROOT / "checkpoints" / f"baseline_{name}_best.pt"
        if not ckpt_path.exists():
            return None
        try:
            ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
            state = ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt
            input_dim = self._detect_baseline_input_dim(state, name)
            model = cls(input_dim=input_dim)
            model.load_state_dict(state, strict=True)
            model.to(self.device)
            model.eval()
            model._input_dim = input_dim
            self._baseline_cache[name] = model
            return model
        except Exception as e:
            print(f"[engine] Failed to load baseline {name}: {e}")
            return None

    def available_baselines(self) -> List[str]:
        result = []
        for name in _BASELINE_CLASSES:
            ckpt_path = _PROJECT_ROOT / "checkpoints" / f"baseline_{name}_best.pt"
            if ckpt_path.exists():
                result.append(name)
        return result

    # ── normalisation ───────────────────────────────────────────────────────

    def _normalise(self, arr: np.ndarray, key: str) -> np.ndarray:
        mean, std = self.norm_stats.get(key, (0.0, 1.0))
        return (arr - mean) / max(std, 1e-15)

    def _denormalise(self, arr: np.ndarray, key: str) -> np.ndarray:
        mean, std = self.norm_stats.get(key, (0.0, 1.0))
        return arr * std + mean

    # ── inference ───────────────────────────────────────────────────────────

    def predict(
        self,
        delta_lambda: List[float],
        q_signal: Optional[List[float]] = None,
        return_physics: bool = False,
    ) -> dict:
        """Run inference on a single Δλ window (physical units, meters)."""
        arr = np.asarray(delta_lambda, dtype=np.float64).reshape(-1, 1)
        L = int(arr.shape[0])
        if L < 1:
            raise ValueError("delta_lambda must contain at least one sample.")

        if L < self.input_window:
            pad = np.full((self.input_window - L, 1), arr[-1], dtype=np.float64)
            arr_padded = np.concatenate([arr, pad], axis=0)
        else:
            arr_padded = arr[: self.input_window]
            L = self.input_window

        arr_norm = self._normalise(arr_padded, "delta_lambda").astype(np.float32)
        tensor = torch.from_numpy(arr_norm).unsqueeze(0).to(self.device)

        q_tensor = None
        if q_signal is not None:
            q_arr = np.asarray(q_signal, dtype=np.float64).reshape(-1, 1)
            if len(q_arr) < self.input_window:
                q_pad = np.full((self.input_window - len(q_arr), 1), q_arr[-1])
                q_arr = np.concatenate([q_arr, q_pad])
            else:
                q_arr = q_arr[: self.input_window]
            q_norm = self._normalise(q_arr, "Q").astype(np.float32)
            q_tensor = torch.from_numpy(q_norm).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out = self.model(tensor, q=q_tensor)

        T_hat = out["T_hat"].cpu().numpy().squeeze()  # (W,)
        eps_hat = out["epsilon_hat"].cpu().numpy().squeeze()

        T_phys = self._denormalise(T_hat, "T_true")[:L]
        eps_phys = self._denormalise(eps_hat, "epsilon_true")[:L]

        result: dict = {
            "temperature": T_phys.tolist(),
            "strain": eps_phys.tolist(),
            "sequence_length": int(L),
        }

        if return_physics:
            fbg = self.model.fbg
            K_eps = fbg.K_epsilon.item()
            K_T = fbg.K_T.item()
            lam_B = fbg.lambda_B.item()
            dl_phys = np.asarray(delta_lambda[:L], dtype=np.float64)
            residual = dl_phys / lam_B - K_eps * eps_phys - K_T * T_phys

            T_base = out.get("T_base")
            eps_base = out.get("epsilon_base")
            if T_base is not None:
                T_base_phys = self._denormalise(T_base.cpu().numpy().squeeze(), "T_true")[:L]
                eps_base_phys = self._denormalise(eps_base.cpu().numpy().squeeze(), "epsilon_true")[:L]
            else:
                T_base_phys = np.zeros(L)
                eps_base_phys = np.zeros(L)

            result["physics"] = {
                "fbg_residual": residual.tolist(),
                "T_baseline": T_base_phys.tolist(),
                "epsilon_baseline": eps_base_phys.tolist(),
            }

        return result

    def predict_baseline(
        self,
        model_name: str,
        delta_lambda: List[float],
        q_signal: Optional[List[float]] = None,
    ) -> Optional[dict]:
        mdl = self._get_baseline(model_name)
        if mdl is None:
            return None
        arr = np.asarray(delta_lambda, dtype=np.float64).reshape(-1, 1)
        L = min(len(arr), self.input_window)
        if len(arr) < self.input_window:
            pad = np.full((self.input_window - len(arr), 1), arr[-1])
            arr = np.concatenate([arr, pad])
        else:
            arr = arr[: self.input_window]
        arr_norm = self._normalise(arr, "delta_lambda").astype(np.float32)
        dl_t = torch.from_numpy(arr_norm).unsqueeze(0).to(self.device)
        batch = {"delta_lambda": dl_t}
        input_dim = getattr(mdl, "_input_dim", 2)
        if q_signal is not None and input_dim >= 2:
            q_arr = np.asarray(q_signal, dtype=np.float64).reshape(-1, 1)
            if len(q_arr) < self.input_window:
                q_pad = np.full((self.input_window - len(q_arr), 1), q_arr[-1])
                q_arr = np.concatenate([q_arr, q_pad])
            else:
                q_arr = q_arr[: self.input_window]
            q_norm = self._normalise(q_arr, "Q").astype(np.float32)
            batch["Q"] = torch.from_numpy(q_norm).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = mdl(batch)
        T_hat = out["T_hat"].cpu().numpy().squeeze()
        eps_hat = out["eps_hat"].cpu().numpy().squeeze()
        T_phys = self._denormalise(T_hat, "T_true")[:L]
        eps_phys = self._denormalise(eps_hat, "epsilon_true")[:L]
        return {
            "temperature": T_phys.tolist(),
            "strain": eps_phys.tolist(),
            "sequence_length": int(L),
        }

    def predict_batch(
        self,
        windows: List[List[float]],
        return_physics: bool = False,
        q_windows: Optional[List[List[float]]] = None,
    ) -> Tuple[List[dict], float]:
        """Batch inference. Returns (results_list, latency_ms)."""
        if q_windows is not None and len(q_windows) != len(windows):
            raise ValueError("q_windows must have the same length as windows")
        t0 = time.perf_counter()
        results = []
        for i, w in enumerate(windows):
            q = q_windows[i] if q_windows is not None else None
            results.append(self.predict(w, q_signal=q, return_physics=return_physics))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return results, latency_ms

    def predict_batch_baseline(
        self,
        model_name: str,
        windows: List[List[float]],
        q_windows: Optional[List[List[float]]] = None,
    ) -> Tuple[List[dict], float]:
        if q_windows is not None and len(q_windows) != len(windows):
            raise ValueError("q_windows must have the same length as windows")
        t0 = time.perf_counter()
        results: List[dict] = []
        for i, w in enumerate(windows):
            q = q_windows[i] if q_windows is not None else None
            res = self.predict_baseline(model_name, w, q_signal=q)
            if res is None:
                results.append({"temperature": [], "strain": [], "sequence_length": 0})
            else:
                results.append(res)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return results, latency_ms

    # ── streaming mode ──────────────────────────────────────────────────────

    def stream_sample(self, value: float, session_id: str = "default") -> dict:
        """Append one Δλ sample to the sliding window for *session_id*.

        Returns predictions when the window is full.
        """
        buf = self._stream_buffers[session_id]
        buf.append(value)
        if len(buf) < self.input_window:
            return {
                "ready": False,
                "buffer_length": len(buf),
                "temperature": None,
                "strain": None,
            }
        result = self.predict(list(buf), return_physics=False)
        return {
            "ready": True,
            "buffer_length": len(buf),
            "temperature": result["temperature"],
            "strain": result["strain"],
        }

    def reset_stream(self, session_id: str = "default") -> None:
        self._stream_buffers.pop(session_id, None)

    def simulate(
        self,
        scenario: str = "UDDS",
        n: int = 128,
        seed: int = 42,
        models: Optional[List[str]] = None,
    ) -> dict:
        if models is None:
            models = ["FBG-PhysNet"]
        signal = simulate_fbg_signal(scenario=scenario, n=n, seed=seed)
        dl = signal["delta_lambda"]
        q = signal["Q"]
        predictions: dict = {}
        for mdl_name in models:
            t0 = time.perf_counter()
            if mdl_name in ("FBG-PhysNet", "DynOptic-RWKV", "DynOptic"):
                res = self.predict(dl, q_signal=q)
            else:
                res = self.predict_baseline(mdl_name, dl, q_signal=q)
            elapsed = (time.perf_counter() - t0) * 1000.0
            if res is not None:
                predictions[mdl_name] = {
                    "temperature": res["temperature"],
                    "strain": res["strain"],
                    "latency_ms": round(elapsed, 2),
                }
        return {
            "signal": signal,
            "predictions": predictions,
            "scenario_info": SCENARIOS.get(scenario, {}),
        }
