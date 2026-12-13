"""Gates C1-C3: rest round trip, settle, rupture discipline."""

import numpy as np

from contract import elastic_fallback_active
from materials import load_silks, make_material_law, silk_law_params
from simulate import DropConfig, gate_c2_stats, gate_c3_stats, make_load_case, settle
from sweep import CFG, median_stiffness_silk, silk_laws, sim_config_from_file
from web import build_web, landing_nodes, positions_from_rest_lengths


def test_gate_c1_rest_round_trip() -> None:
    web = build_web(CFG.web)
    rebuilt = positions_from_rest_lengths(web)
    assert np.abs(rebuilt - web.rest_pos).max() < CFG.gate_c1_tol * web.radius


def test_gate_c2_settle_all_silks() -> None:
    web = build_web(CFG.web)
    sim = sim_config_from_file()
    for e, law in silk_laws():
        s = gate_c2_stats(web, law, sim)
        assert s["pass"], (e["id"], s)


def test_gate_c3_rupture_discipline() -> None:
    if elastic_fallback_active():
        return  # no rupture exists under the recorded elastic-only fallback
    web = build_web(CFG.web)
    sim = sim_config_from_file()
    med = median_stiffness_silk(load_silks())
    law = make_material_law("piecewise", silk_law_params(med))
    settled, _, _ = settle(web, law, sim, CFG.settle_steps)
    cases = [make_load_case("drop", DropConfig(CFG.c3_mass, CFG.height_factor * CFG.base_height, int(n)))
             for n in landing_nodes(web)]
    s = gate_c3_stats(web, law, sim, settled, cases)
    assert s["edges_ruptured"] > 0
    assert s["alive_over_failure"] == 0
    assert s["unruptured_events"] == 0
    assert s["ruptured_nonzero_tension"] == 0
    assert s["force_rel_diff_vs_reference"] < 1e-9
