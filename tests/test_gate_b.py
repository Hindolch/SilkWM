"""Gate B: piecewise material law against the analytic value."""

import numpy as np
import pytest

from materials import LawParams, load_silks, make_material_law, silk_law_params
from sweep import CFG, gate_b_max_error, gate_b_samples


def test_gate_b_synthetic_edge() -> None:
    p = LawParams(E1=10.0, yield_strain=0.03, E2=2.5, failure_strain=0.25)
    eps = gate_b_samples(p)
    assert eps.size == 20
    regimes = {
        "slack": np.sum(eps <= 0), "elastic": np.sum((eps > 0) & (eps <= p.yield_strain)),
        "yield": np.sum((eps > p.yield_strain) & (eps <= p.failure_strain)),
        "failed": np.sum(eps > p.failure_strain),
    }
    assert all(v > 0 for v in regimes.values()), regimes
    rel, zero_bad = gate_b_max_error(p)
    assert rel < CFG.gate_b_rtol
    assert zero_bad == 0


def test_gate_b_every_selected_silk() -> None:
    for e in load_silks():
        rel, zero_bad = gate_b_max_error(silk_law_params(e))
        assert rel < CFG.gate_b_rtol and zero_bad == 0, e["id"]


def test_unknown_law_raises() -> None:
    with pytest.raises(ValueError):
        make_material_law("nonsense", LawParams(1.0, 0.1, 1.0, 0.2))
