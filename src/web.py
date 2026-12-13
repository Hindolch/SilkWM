"""Orb-web geometry (stage A). Topology is fixed for the whole MVP.

Node order (fixed by construction):
    0                         hub, at the origin
    1 + n_radials*k + i       spiral node on radial i, turn k  (k = 0..n_turns-1)
    1 + n_spiral + i          frame node at the outer end of radial i
    1 + n_spiral + n_radials + a   anchor a (pinned rim node)

Edge order (fixed by construction): radial chains (hub -> turn 0 -> ... -> frame,
radial by radial), then the spiral (one continuous Archimedean spiral visiting the
radials in order), then the frame ring, then the anchor lines (two per anchor, to the
two nearest frame nodes).

Material ids: 0 = radial, 1 = spiral (capture), 2 = frame and anchor lines. All three
use the silk's law; they differ in cross-section only. Rest state is planar in z = 0
and tension-free: rest lengths equal the constructed edge lengths.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from contract import N_LANDING_NODES, WEB_JSON

MAT_RADIAL: int = 0
MAT_SPIRAL: int = 1
MAT_FRAME: int = 2


@dataclass(frozen=True)
class WebConfig:
    """Geometry and thread constants. Lengths in m, density in kg/m^3."""

    n_radials: int = 12
    n_turns: int = 8
    n_anchors: int = 8
    r_inner: float = 0.010     # spiral radius at (radial 0, turn 0)
    r_outer: float = 0.080     # spiral radius at (last radial, last turn)
    r_frame: float = 0.100
    r_anchor: float = 0.130    # web_radius used by the gates
    anchor_offset: float = np.pi / 8.0
    # Thread diameters [m]: a modelling choice, not silk data. Frame threads are
    # thicker than radials, capture spiral thinner, as in real orb webs.
    diameter: tuple[float, float, float] = (4.0e-6, 2.0e-6, 8.0e-6)
    density: float = 1300.0    # silk fibre density [kg/m^3]


@dataclass(frozen=True)
class Web:
    """Fixed web topology and rest state. Arrays are read-only by convention."""

    config: WebConfig
    rest_pos: npt.NDArray[np.float64]      # (N, 3)
    edges: npt.NDArray[np.int64]           # (E, 2), node i -> node j
    material_id: npt.NDArray[np.int64]     # (E,)
    rest_length: npt.NDArray[np.float64]   # (E,)
    area: npt.NDArray[np.float64]          # (E,) cross-section [m^2]
    node_mass: npt.NDArray[np.float64]     # (N,) lumped thread mass [kg]
    pinned: npt.NDArray[np.bool_]          # (N,)
    hub: int
    rim: npt.NDArray[np.int64]             # (n_anchors,) anchor node indices

    @property
    def n_nodes(self) -> int:
        return int(self.rest_pos.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.edges.shape[0])

    @property
    def radius(self) -> float:
        return float(self.config.r_anchor)


def spiral_node(cfg: WebConfig, radial: int, turn: int) -> int:
    return 1 + cfg.n_radials * turn + radial


def frame_node(cfg: WebConfig, radial: int) -> int:
    return 1 + cfg.n_radials * cfg.n_turns + radial


def anchor_node(cfg: WebConfig, anchor: int) -> int:
    return 1 + cfg.n_radials * cfg.n_turns + cfg.n_radials + anchor


def _spiral_radius(cfg: WebConfig, radial: int, turn: int) -> float:
    n_steps = cfg.n_radials * cfg.n_turns - 1
    u = (cfg.n_radials * turn + radial) / n_steps
    return cfg.r_inner + (cfg.r_outer - cfg.r_inner) * u


def _anchor_frame_pairs(cfg: WebConfig) -> list[tuple[int, int]]:
    """(anchor, radial) pairs: each anchor to its two angularly nearest frame nodes."""
    pairs: list[tuple[int, int]] = []
    radial_angles = 2.0 * np.pi * np.arange(cfg.n_radials) / cfg.n_radials
    for a in range(cfg.n_anchors):
        phi = 2.0 * np.pi * a / cfg.n_anchors + cfg.anchor_offset
        gap = np.abs((radial_angles - phi + np.pi) % (2.0 * np.pi) - np.pi)
        order = np.lexsort((np.arange(cfg.n_radials), gap))
        pairs.extend((a, int(r)) for r in order[:2])
    return pairs


def build_web(cfg: WebConfig = WebConfig()) -> Web:
    """Construct the fixed orb web: node positions, edges, material ids, masses."""
    nr, nt = cfg.n_radials, cfg.n_turns
    n_nodes = 1 + nr * nt + nr + cfg.n_anchors
    pos = np.zeros((n_nodes, 3))
    theta = 2.0 * np.pi * np.arange(nr) / nr
    for k in range(nt):
        for i in range(nr):
            r = _spiral_radius(cfg, i, k)
            pos[spiral_node(cfg, i, k), :2] = r * np.cos(theta[i]), r * np.sin(theta[i])
    for i in range(nr):
        pos[frame_node(cfg, i), :2] = cfg.r_frame * np.cos(theta[i]), cfg.r_frame * np.sin(theta[i])
    for a in range(cfg.n_anchors):
        phi = 2.0 * np.pi * a / cfg.n_anchors + cfg.anchor_offset
        pos[anchor_node(cfg, a), :2] = cfg.r_anchor * np.cos(phi), cfg.r_anchor * np.sin(phi)

    edges: list[tuple[int, int]] = []
    mats: list[int] = []
    for i in range(nr):
        chain = [0] + [spiral_node(cfg, i, k) for k in range(nt)] + [frame_node(cfg, i)]
        for a, b in zip(chain[:-1], chain[1:]):
            edges.append((a, b))
            mats.append(MAT_RADIAL)
    spiral_seq = [spiral_node(cfg, i, k) for k in range(nt) for i in range(nr)]
    for a, b in zip(spiral_seq[:-1], spiral_seq[1:]):
        edges.append((a, b))
        mats.append(MAT_SPIRAL)
    for i in range(nr):
        edges.append((frame_node(cfg, i), frame_node(cfg, (i + 1) % nr)))
        mats.append(MAT_FRAME)
    for a, r in _anchor_frame_pairs(cfg):
        edges.append((frame_node(cfg, r), anchor_node(cfg, a)))
        mats.append(MAT_FRAME)

    e = np.asarray(edges, dtype=np.int64)
    mat = np.asarray(mats, dtype=np.int64)
    rest_length = np.linalg.norm(pos[e[:, 1]] - pos[e[:, 0]], axis=1)
    diam = np.asarray(cfg.diameter)[mat]
    area = np.pi * (0.5 * diam) ** 2
    node_mass = np.zeros(n_nodes)
    edge_mass = cfg.density * area * rest_length
    np.add.at(node_mass, e[:, 0], 0.5 * edge_mass)
    np.add.at(node_mass, e[:, 1], 0.5 * edge_mass)
    rim = np.array([anchor_node(cfg, a) for a in range(cfg.n_anchors)], dtype=np.int64)
    pinned = np.zeros(n_nodes, dtype=bool)
    pinned[rim] = True
    return Web(cfg, pos, e, mat, rest_length, area, node_mass, pinned, 0, rim)


# ------------------------------------------------------------------ gate A / C1


def reachable_from_hub(web: Web) -> npt.NDArray[np.bool_]:
    """Breadth-first search over undirected edges; (N,) mask of reachable nodes."""
    adj: list[list[int]] = [[] for _ in range(web.n_nodes)]
    for a, b in web.edges:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    seen = np.zeros(web.n_nodes, dtype=bool)
    seen[web.hub] = True
    queue = deque([web.hub])
    while queue:
        n = queue.popleft()
        for m in adj[n]:
            if not seen[m]:
                seen[m] = True
                queue.append(m)
    return seen


def gate_a_stats(web: Web) -> dict[str, int | bool]:
    reach = reachable_from_hub(web)
    return {
        "nodes": web.n_nodes,
        "edges": web.n_edges,
        "reachable": int(reach.sum()),
        "rim_nodes": int(web.rim.size),
        "rim_pinned": int(web.pinned[web.rim].sum()),
        "planar": bool(np.all(web.rest_pos[:, 2] == 0.0)),
    }


def positions_from_rest_lengths(web: Web) -> npt.NDArray[np.float64]:
    """Rebuild node positions using only topology and rest lengths (gate C1).

    Hub at the origin, radial 0 along +x. Radii come from summing rest lengths along
    each radial chain; the angle between consecutive radials comes from the turn-0
    spiral chord by the law of cosines; anchors by two-circle trilateration from their
    frame nodes, taking the intersection farther from the hub.
    """
    cfg = web.config
    nr, nt = cfg.n_radials, cfg.n_turns
    length = {(int(a), int(b)): float(l) for (a, b), l in zip(web.edges, web.rest_length)}
    length.update({(b, a): l for (a, b), l in list(length.items())})

    radii = np.zeros((nr, nt + 1))  # column nt is the frame node
    for i in range(nr):
        chain = [0] + [spiral_node(cfg, i, k) for k in range(nt)] + [frame_node(cfg, i)]
        radii[i] = np.cumsum([length[(a, b)] for a, b in zip(chain[:-1], chain[1:])])

    angle = np.zeros(nr)
    for i in range(nr - 1):
        r1, r2 = radii[i, 0], radii[i + 1, 0]
        c = length[(spiral_node(cfg, i, 0), spiral_node(cfg, i + 1, 0))]
        cos_d = (r1**2 + r2**2 - c**2) / (2.0 * r1 * r2)
        angle[i + 1] = angle[i] + np.arccos(np.clip(cos_d, -1.0, 1.0))

    pos = np.zeros((web.n_nodes, 3))
    for i in range(nr):
        for k in range(nt):
            pos[spiral_node(cfg, i, k), :2] = radii[i, k] * np.cos(angle[i]), radii[i, k] * np.sin(angle[i])
        pos[frame_node(cfg, i), :2] = radii[i, nt] * np.cos(angle[i]), radii[i, nt] * np.sin(angle[i])

    by_anchor: dict[int, list[int]] = {}
    for a, r in _anchor_frame_pairs(cfg):
        by_anchor.setdefault(a, []).append(r)
    for a, (ra, rb) in by_anchor.items():
        n = anchor_node(cfg, a)
        pa, pb = pos[frame_node(cfg, ra), :2], pos[frame_node(cfg, rb), :2]
        la, lb = length[(frame_node(cfg, ra), n)], length[(frame_node(cfg, rb), n)]
        d = float(np.linalg.norm(pb - pa))
        x = (la**2 - lb**2 + d**2) / (2.0 * d)
        h = np.sqrt(max(la**2 - x**2, 0.0))
        base = pa + x * (pb - pa) / d
        perp = np.array([-(pb - pa)[1], (pb - pa)[0]]) / d
        cands = [base + h * perp, base - h * perp]
        pos[n, :2] = max(cands, key=lambda p: float(np.linalg.norm(p)))
    return pos


# ------------------------------------------------------------- landing / export


def landing_nodes(web: Web) -> npt.NDArray[np.int64]:
    """8 landing nodes, one per spiral turn, radials stepping by 5 (8 distinct angles).

    Deterministic and identical for every silk; spread from hub to outer turn and
    around the full circle.
    """
    cfg = web.config
    if cfg.n_turns != N_LANDING_NODES:
        raise ValueError("landing-node rule assumes one node per spiral turn")
    nodes = [spiral_node(cfg, (5 * k) % cfg.n_radials, k) for k in range(cfg.n_turns)]
    return np.asarray(nodes, dtype=np.int64)


def topology_hash(web: Web) -> str:
    """SHA-256 over node count, edge list and material ids: the topology identity."""
    h = hashlib.sha256()
    h.update(np.int64(web.n_nodes).tobytes())
    h.update(np.ascontiguousarray(web.edges, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(web.material_id, dtype=np.int64).tobytes())
    return h.hexdigest()


def write_web_json(web: Web) -> None:
    payload = {
        "topology_hash": topology_hash(web),
        "n_nodes": web.n_nodes,
        "n_edges": web.n_edges,
        "web_radius": web.radius,
        "hub": web.hub,
        "rim": web.rim.tolist(),
        "pinned": web.pinned.tolist(),
        "landing_nodes": landing_nodes(web).tolist(),
        "rest_pos": web.rest_pos.tolist(),
        "edges": web.edges.tolist(),
        "material_id": web.material_id.tolist(),
        "material_id_names": {"0": "radial", "1": "spiral", "2": "frame"},
        "rest_length": web.rest_length.tolist(),
        "area": web.area.tolist(),
        "node_mass": web.node_mass.tolist(),
    }
    WEB_JSON.parent.mkdir(parents=True, exist_ok=True)
    WEB_JSON.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
