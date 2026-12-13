"""Gates D0, D1, D2, D: property table, deduplication, holdout, silks.json."""

import numpy as np

from contract import N_SILKS, SILKS_JSON
from materials import (
    MIN_DISTINCT_MATERIALS, build_silk_entries, check_schema, deduplicate_materials,
    gate_d2_problems, gate_d_problems, load_property_table, load_silks, select_silks,
)


def test_gate_d0_schema() -> None:
    assert check_schema(load_property_table()) == []


def test_gate_d1_distinct_materials() -> None:
    dd = deduplicate_materials(load_property_table())
    assert len(dd.materials) >= MIN_DISTINCT_MATERIALS
    keys = dd.materials[["strength_r", "strain_r", "E_r", "toughness_r"]]
    assert not keys.duplicated().any()


def test_silks_json_reproducible() -> None:
    m = deduplicate_materials(load_property_table()).materials
    assert build_silk_entries(m, select_silks(m)) == load_silks()


def test_gate_d2_holdout_distinct() -> None:
    assert gate_d2_problems(load_silks()) == []


def test_gate_d_silks_json() -> None:
    entries = load_silks()
    assert SILKS_JSON.exists()
    assert gate_d_problems(entries) == []
    assert len(entries) == N_SILKS
    for e in entries:
        assert all(k in e for k in ("idv", "species", "measured_sd", "heldout", "source_row"))
        assert np.isfinite([e["E1"], e["yield_strain"], e["E2"], e["failure_strain"]]).all()
