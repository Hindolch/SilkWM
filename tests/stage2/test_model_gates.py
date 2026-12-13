"""Stage 2 gates, re-checked from results/metrics.json and the checkpoint."""

import json

import numpy as np
import pytest
import torch

from contract import RESULTS_DIR, RUN_LOG, run_log_text
from train import CHECKPOINT_DIR, load_dataset

METRICS = RESULTS_DIR / "metrics.json"
pytestmark = pytest.mark.skipif(not METRICS.exists(), reason="stage 2 has not produced metrics.json")


def _logged(text: str) -> bool:
    """True if the local run log records `text`. The run log is written by the pipeline and not versioned,
    so on a fresh clone the check is skipped rather than failed."""
    if not RUN_LOG.exists():
        pytest.skip("no local run log (logs/run_log.md)")
    return text in run_log_text()


def _m() -> dict:
    return json.loads(METRICS.read_text(encoding="utf-8"))


@pytest.mark.skipif(not (CHECKPOINT_DIR / "model.pt").exists(), reason="no trained stage-2 model (src/train.py)")
def test_splits_disjoint_by_rollout() -> None:
    ck = torch.load(CHECKPOINT_DIR / "model.pt", weights_only=False)
    ds = load_dataset()
    files = {k: {ds.files[i] for i in v} for k, v in ck["splits"].items()}
    assert not (files["train"] & files["val"]) and not (files["train"] & files["test"])
    assert not (files["val"] & files["test"])
    held = {ds.silk[i] for i in ck["splits"]["test"]}
    assert held.isdisjoint({ds.silk[i] for i in ck["splits"]["train"] + ck["splits"]["val"]})


def test_gate1_learning_or_fallback() -> None:
    g = _m()["gate1"]
    assert g["pass"] or _logged("FALLBACK: latent-loss-flat")


def test_gate2_anticipation_or_fallback() -> None:
    m = _m()
    t = m["val"]["ttf"]
    passed = t["mae"] is not None and t["mae"] <= 0.8 * t["baseline_mae"]
    assert passed == m["gate2"]["pass"]
    assert passed or _logged("FALLBACK: no-anticipation")


def test_gate3_rollout_or_reduced_render() -> None:
    m = _m()
    curve = np.asarray(m["val"]["rmse_curve"])
    assert np.isclose(curve[10], m["gate3"]["rmse_at_10"])
    if not m["gate3"]["pass"]:
        assert m["render_frames"] < 120 and np.all(curve[: m["render_frames"]] < 0.05)


def test_gate4_heldout_recorded() -> None:
    m = _m()
    t = m["test"]["ttf"]
    assert t["n_ruptured"] >= 0 and _logged("Gate 4 (held-out honesty)")
    if t["mae"] is not None and t["mae"] >= t["baseline_mae"]:
        assert _logged("FINDING: no cross-material generalisation")
