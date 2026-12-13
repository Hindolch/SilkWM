"""Gate A: geometry."""

from web import build_web, gate_a_stats, landing_nodes


def test_gate_a_geometry() -> None:
    web = build_web()
    s = gate_a_stats(web)
    assert 100 <= s["nodes"] <= 200
    assert s["reachable"] == s["nodes"]
    assert s["rim_nodes"] == 8 and s["rim_pinned"] == 8
    assert s["planar"]


def test_landing_nodes_free_and_distinct() -> None:
    web = build_web()
    nodes = landing_nodes(web)
    assert len(set(nodes.tolist())) == 8
    assert not web.pinned[nodes].any()
