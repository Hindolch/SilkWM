"""Gate F: 384 contract-conforming rollouts, no held-out leakage."""

import json

import numpy as np
import pytest

from contract import (
    HELDOUT_DIR, N_ROLLOUTS, TRAIN_DIR, WEB_JSON, parse_rollout_filename, validate_rollout,
)
from materials import load_silks

# Every gate-F check reads the written rollouts; without them the checks would pass vacuously.
pytestmark = pytest.mark.skipif(not any(TRAIN_DIR.glob("*.npz")), reason="no stage-1 rollouts in data/rollouts/ (generate them with src/sweep.py)")


def _files():
    return sorted(TRAIN_DIR.glob("*.npz")) + sorted(HELDOUT_DIR.glob("*.npz"))


def test_gate_f_file_count() -> None:
    assert len(_files()) == N_ROLLOUTS


def test_gate_f_no_heldout_in_train() -> None:
    held = {e["id"] for e in load_silks() if e["heldout"]}
    in_train = {parse_rollout_filename(f.name)[0] for f in TRAIN_DIR.glob("*.npz")}
    assert held.isdisjoint(in_train), held & in_train
    in_held = {parse_rollout_filename(f.name)[0] for f in HELDOUT_DIR.glob("*.npz")}
    assert in_held == held


def test_gate_f_contract_and_rupture_discipline() -> None:
    web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    silks = {e["id"]: e for e in load_silks()}
    for f in _files():
        with np.load(f) as z:
            arrays = {k: z[k] for k in z.files}
        assert validate_rollout(arrays, web["n_nodes"], web["n_edges"]) == [], f.name
        sid, node, _ = parse_rollout_filename(f.name)
        fail = silks[sid]["failure_strain"]
        # gate C3 on recorded frames: any edge above failure is already ruptured
        assert not np.any((arrays["strain"] > np.float32(fail) * (1 + 1e-6)) & ~arrays["ruptured"]), f.name
        assert int(arrays["drop"][2]) == node
