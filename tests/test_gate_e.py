"""Gate E: calibrated grid rupture fraction, re-measured from the written rollouts."""

import json

import numpy as np
import pytest

from contract import CALIBRATION_JSON, HELDOUT_DIR, N_CASES, RUN_LOG, TRAIN_DIR, run_log_text


def _logged(text: str) -> bool:
    """True if the local run log records `text`. The run log is written by the pipeline and not versioned,
    so on a fresh clone the check is skipped rather than failed."""
    if not RUN_LOG.exists():
        pytest.skip("no local run log (logs/run_log.md)")
    return text in run_log_text()


def _cal() -> dict:
    return json.loads(CALIBRATION_JSON.read_text(encoding="utf-8"))


@pytest.mark.skipif(not any(TRAIN_DIR.glob("*.npz")), reason="no stage-1 rollouts in data/rollouts/ (generate them with src/sweep.py)")
def test_gate_e_grid_fraction() -> None:
    """Pooled fraction over every rollout on disk matches the recorded re-check.

    Lower band 0.30 always applies. Above the 0.80 upper band is accepted only for the
    widened 6-case grid, and only when that acceptance is recorded in calibration.json.
    """
    cal = _cal()
    rec = cal["gate_e_recheck"]
    frames = []
    for f in sorted(TRAIN_DIR.glob("*.npz")) + sorted(HELDOUT_DIR.glob("*.npz")):
        with np.load(f) as z:
            frames.append(int(z["first_rupture"]))
    frames = np.array(frames)
    lo, hi = rec["window"]
    frac = float(np.mean((frames >= lo) & (frames <= hi)))
    assert np.isclose(frac, rec["fraction"])
    assert frac >= rec["band"][0]
    if frac > rec["band"][1]:
        assert rec["upper_band_exceeded_accepted"] and rec["cases"] == N_CASES == 6
        assert _logged("Gate E (re-check, 6-case grid)")


def test_gate_e_calibrated_grid_band() -> None:
    """The original stage-E gate on the 4 calibrated cases stays in band (or recorded fallback)."""
    cal = _cal()
    if cal["fallback"]:
        assert _logged(cal["fallback"])
    else:
        assert cal["gate_e_band"][0] <= cal["gate_e_fraction"] <= cal["gate_e_band"][1]


def test_calibration_grid_shape() -> None:
    cal = _cal()
    grid = sorted(cal["grid"], key=lambda g: g["case"])
    assert len(grid) == N_CASES == 6
    base, extra = grid[:4], grid[4:]
    masses = sorted({g["mass"] for g in base})
    heights = sorted({g["height"] for g in base})
    assert np.isclose(masses[0], cal["mass"])
    assert np.isclose(masses[1] / masses[0], 1.4)
    assert np.isclose(heights[1] / heights[0], 1.5)
    assert [g["mass"] for g in extra] == [m * 1.4 for m in masses]
    assert all(g["height"] == 0.10 for g in extra)
