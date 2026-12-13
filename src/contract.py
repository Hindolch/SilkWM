"""File contract shared by every stage of the silk world-model MVP.

Stages share nothing in memory. Everything one stage hands to the next is a
file described here, and this module is the single place that describes it.
Defined before any physics; change it never.

Layout (all paths relative to the repo root)::

    data/
      silks.json                 12 silks: id, source_row, idv, species, E1, yield_strain,
                                 E2, failure_strain (law parameters), the four measured
                                 properties and their SDs, heldout flag
      web.json                   fixed topology: rest positions, edges, material ids,
                                 pinned mask, landing nodes, topology hash
      calibration.json           chosen mass/height grid + the gate stats that justified it
      rollouts/train/<silk>_<node>_<case>.npz
      rollouts/heldout/<silk>_<node>_<case>.npz

Each rollout ``.npz`` holds, with T = 120 frames, N nodes and E edges:

    pos           float32 (T, N, 3)  node positions [m]
    vel           float32 (T, N, 3)  node velocities [m/s]
    strain        float32 (T, E)     per-edge engineering strain, L / L0 - 1. Geometric
                                     for every edge, ruptured or not: a ruptured edge's
                                     strain is the node-pair separation, not a thread
                                     strain, so consumers should mask with ``ruptured``.
    ruptured      bool    (T, E)     cumulative rupture mask, monotone non-decreasing in T
    material      float32 (4,)       law parameters [E1 GPa, yield_strain, E2 GPa,
                                     failure_strain] (MATERIAL_FIELDS order)
    drop          float32 (3,)       [mass kg, height m, landing node index]
    first_rupture int32   ()         frame of the first rupture, or -1

Node order and edge order are fixed by construction (see ``web.py``) and identical
across every rollout; ``web.json`` stores the topology hash that proves it.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

SEED: int = 0

ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT / "data"
RAW_TABLE: Path = DATA_DIR / "raw" / "silkome_masp.csv"
SILKS_JSON: Path = DATA_DIR / "silks.json"
WEB_JSON: Path = DATA_DIR / "web.json"
CALIBRATION_JSON: Path = DATA_DIR / "calibration.json"
ROLLOUT_DIR: Path = DATA_DIR / "rollouts"
TRAIN_DIR: Path = ROLLOUT_DIR / "train"
HELDOUT_DIR: Path = ROLLOUT_DIR / "heldout"
RESULTS_DIR: Path = ROOT / "results"
RUN_LOG: Path = ROOT / "logs" / "run_log.md"   # local and git-ignored: gate values, fallbacks, findings

T_FRAMES: int = 120
N_SILKS: int = 12
N_HELDOUT: int = 2
N_LANDING_NODES: int = 8
# 6 drop cases per (silk, landing node): the 4-case calibrated grid (2 masses x 2
# heights) plus 2 heavier cases (both masses x 1.4 at 0.10 m), added before stage 2
# without re-running calibration.
N_CASES: int = 6
N_ROLLOUTS: int = N_SILKS * N_LANDING_NODES * N_CASES

MATERIAL_FIELDS: tuple[str, ...] = ("E1", "yield_strain", "E2", "failure_strain")
DROP_FIELDS: tuple[str, ...] = ("mass", "height", "landing_node")

# Written to the run log by stage 1 if gate C2 forces the elastic fallback.
# Downstream stages search the log for this exact string.
ELASTIC_FALLBACK_FLAG: str = "FALLBACK: elastic-only"
BLOCKED_PREFIX: str = "BLOCKED:"

ROLLOUT_KEYS: tuple[str, ...] = (
    "pos", "vel", "strain", "ruptured", "material", "drop", "first_rupture",
)


def rollout_filename(silk_id: str, landing_node: int, case: int) -> str:
    """Return ``<silk>_<node>_<case>.npz``; silk ids contain no underscore."""
    if "_" in silk_id:
        raise ValueError(f"silk id must not contain '_': {silk_id!r}")
    return f"{silk_id}_n{landing_node:03d}_c{case}.npz"


def parse_rollout_filename(name: str) -> tuple[str, int, int]:
    """Inverse of :func:`rollout_filename`: return (silk_id, landing_node, case)."""
    stem = Path(name).stem
    silk_id, node, case = stem.split("_")
    return silk_id, int(node.removeprefix("n")), int(case.removeprefix("c"))


def validate_rollout(arrays: Mapping[str, Any], n_nodes: int, n_edges: int) -> list[str]:
    """Check one rollout against the contract.

    Returns a list of human-readable violations; an empty list means the rollout
    conforms. Checks keys, shapes, dtypes, finiteness, the monotone rupture mask and
    the consistency of ``first_rupture`` with that mask.
    """
    errors: list[str] = []
    missing = [k for k in ROLLOUT_KEYS if k not in arrays]
    extra = [k for k in arrays if k not in ROLLOUT_KEYS]
    if missing:
        errors.append(f"missing keys {missing}")
    if extra:
        errors.append(f"unexpected keys {extra}")
    if missing:
        return errors

    spec: dict[str, tuple[Any, tuple[int, ...]]] = {
        "pos": (np.float32, (T_FRAMES, n_nodes, 3)),
        "vel": (np.float32, (T_FRAMES, n_nodes, 3)),
        "strain": (np.float32, (T_FRAMES, n_edges)),
        "ruptured": (np.bool_, (T_FRAMES, n_edges)),
        "material": (np.float32, (len(MATERIAL_FIELDS),)),
        "drop": (np.float32, (len(DROP_FIELDS),)),
        "first_rupture": (np.int32, ()),
    }
    for key, (dtype, shape) in spec.items():
        arr = np.asarray(arrays[key])
        if arr.dtype != dtype:
            errors.append(f"{key}: dtype {arr.dtype}, expected {np.dtype(dtype)}")
        if arr.shape != shape:
            errors.append(f"{key}: shape {arr.shape}, expected {shape}")
    if errors:
        return errors

    for key in ("pos", "vel", "material", "drop"):
        if not np.all(np.isfinite(arrays[key])):
            errors.append(f"{key}: non-finite values")
    if not np.all(np.isfinite(arrays["strain"])):
        errors.append("strain: non-finite values")

    ruptured = np.asarray(arrays["ruptured"])
    if np.any(ruptured[:-1] & ~ruptured[1:]):
        errors.append("ruptured: mask is not monotone non-decreasing in T")
    any_rupt = ruptured.any(axis=1)
    expected_first = int(np.argmax(any_rupt)) if any_rupt.any() else -1
    if int(arrays["first_rupture"]) != expected_first:
        errors.append(
            f"first_rupture {int(arrays['first_rupture'])} inconsistent with mask "
            f"(expected {expected_first})"
        )
    return errors


def append_run_log(lines: str | list[str]) -> None:
    """Append lines to the local run log, which the stages use to record gates, fallbacks and findings."""
    if isinstance(lines, str):
        lines = [lines]
    if not RUN_LOG.exists():
        RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
        RUN_LOG.write_text("# Run log\n\n", encoding="utf-8", newline="\n")
    with RUN_LOG.open("a", encoding="utf-8", newline="\n") as fh:
        for line in lines:
            fh.write(line.rstrip("\n") + "\n")


def utc_stamp() -> str:
    """ISO-8601 UTC timestamp, seconds precision, for log lines."""
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_log_text() -> str:
    """Current run log contents, or an empty string if there is no local run log."""
    return RUN_LOG.read_text(encoding="utf-8") if RUN_LOG.exists() else ""


def elastic_fallback_active() -> bool:
    """True if stage 1 recorded the elastic-only fallback."""
    return ELASTIC_FALLBACK_FLAG in run_log_text()
