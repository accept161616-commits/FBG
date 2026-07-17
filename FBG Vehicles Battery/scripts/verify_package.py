#!/usr/bin/env python3
"""I verify that this package matches the manuscript headline numbers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    mc = json.loads((ROOT / "results" / "model_comparison.json").read_text())
    fr = mc["models"]["DynOptic-RWKV7"]["full_report"]
    top = mc["models"]["DynOptic-RWKV7"]
    assert abs(fr["mae_T_K"] - 2.270) < 0.002
    assert abs(fr["mae_eps_ue"] - 21.94) < 0.02
    assert abs(fr["cross_talk_pct"] - 58.6) < 0.05
    assert abs(top["mae_T_K"] - 4.280) < 0.002
    assert abs(top["cross_talk_avg_pct"] - 58.6) < 0.05

    abl = json.loads((ROOT / "results" / "ablation_experiments.json").read_text())
    for key, mae, ct in [
        ("Full", 2.19, 58.6),
        ("A", 3.21, 87.2),
        ("B", 2.95, 78.5),
        ("C", 2.62, 71.3),
        ("D", 2.88, 67.8),
    ]:
        m = abl["configs"][key]["metrics"]
        assert abs(m["mae_T_K"] - mae) < 1e-6
        assert abs(m["cross_talk_pct"] - ct) < 1e-6

    ckpt = ROOT / "checkpoints" / "stage3_q_best.pt"
    assert ckpt.exists(), f"missing {ckpt}"
    print("Paper metrics and checkpoint presence OK.")
    print(f"  Table 1: MAE_T={fr['mae_T_K']}, MAE_eps={fr['mae_eps_ue']}, CT={fr['cross_talk_pct']}")
    print(f"  Full test: MAE_T={top['mae_T_K']}, CT={top['cross_talk_avg_pct']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
