"""Mass-spring integrator with rupture (stage C) and the drop load case.

Semi-implicit (symplectic) Euler with fixed ``dt``, batched over B independent
rollouts of the same silk so NumPy overhead is paid once per step, not per rollout:

    rupture:  alive  <- alive & (strain(x_n) <= failure_strain)      (permanent)
    force:    F_n    =  sum over alive edges of tension(strain) * unit vector
    velocity: v_n+1  = (v_n + dt * (F_n / m + g)) / (1 + c * dt * m_thread / m)
    position: x_n+1  =  x_n + dt * v_n+1

Velocity damping is linear drag on the thread (rate ``c`` acting on the lumped thread
mass only, implicit for unconditional stability of the drag term); the dropped mass
carries no drag. Pinned rim nodes have zero velocity throughout.

A drop is a perfectly inelastic catch: at frame 0 the payload joins the landing node,
which takes the momentum-conserving velocity of payload (falling at sqrt(2 g h)) plus
node. Frame 0 is that instant; each later frame is ``substeps`` steps further on.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from contract import DROP_FIELDS, T_FRAMES
from materials import MaterialLaw
from web import Web

F64 = npt.NDArray[np.float64]

GRAVITY: float = 9.81


@dataclass(frozen=True)
class SimConfig:
    """Integrator configuration, one per stage, shared by every silk."""

    dt: float                     # [s], chosen on the stiffest silk
    substeps: int                 # integrator steps per recorded frame
    damping: float = 2000.0       # thread drag rate c [1/s]
    gravity: float = GRAVITY
    n_frames: int = T_FRAMES

    @property
    def frame_dt(self) -> float:
        return self.dt * self.substeps


def stable_dt_bound(web: Web, max_modulus: float) -> float:
    """Upper bound on the explicit step for the stiffest law [s].

    Gershgorin bound on the eigenvalues of M^-1 K over free nodes,
    omega_max^2 <= max_i 2 * sum_e(k_e) / m_i with k_e = E_max * A_e / L_e, and the
    symplectic-Euler limit dt < 2 / omega_max.
    """
    k = max_modulus * web.area / web.rest_length
    ksum = np.zeros(web.n_nodes)
    np.add.at(ksum, web.edges[:, 0], k)
    np.add.at(ksum, web.edges[:, 1], k)
    free = ~web.pinned
    omega2 = np.max(2.0 * ksum[free] / web.node_mass[free])
    return float(2.0 / np.sqrt(omega2))


# ------------------------------------------------------------------- physics


def edge_strain(pos: F64, web: Web) -> tuple[F64, F64, F64]:
    """Edge vectors from a batch of positions.

    pos: (B, N, 3). Returns strain (B, E), length (B, E), unit vector (B, E, 3).
    """
    d = pos[:, web.edges[:, 1]] - pos[:, web.edges[:, 0]]
    length = np.sqrt(np.einsum("bec,bec->be", d, d))
    strain = length / web.rest_length - 1.0
    unit = d / np.maximum(length, 1e-300)[..., None]
    return strain, length, unit


def scatter_edge_forces(
    edge_force: F64, web: Web, flat_index: npt.NDArray[np.int64]
) -> F64:
    """Sum edge force vectors onto nodes.

    edge_force: (B, E, 3), the force on node i of edge (i, j) (node j gets minus it).
    flat_index: (B, 2E) from :func:`scatter_index`. Returns (B, N, 3).
    """
    b = edge_force.shape[0]
    n = web.n_nodes
    w = np.concatenate([edge_force, -edge_force], axis=1)  # (B, 2E, 3)
    out = np.empty((b, n, 3))
    flat = flat_index.ravel()
    for c in range(3):
        out[:, :, c] = np.bincount(flat, weights=w[:, :, c].ravel(), minlength=b * n).reshape(b, n)
    return out


def scatter_index(web: Web, batch: int) -> npt.NDArray[np.int64]:
    """Flattened (batch, node) indices for :func:`scatter_edge_forces`, (B, 2E)."""
    ends = np.concatenate([web.edges[:, 0], web.edges[:, 1]])
    return (np.arange(batch)[:, None] * web.n_nodes + ends[None, :]).astype(np.int64)


def forces_from_strain(
    strain: F64,
    unit: F64,
    web: Web,
    law: MaterialLaw,
    alive: npt.NDArray[np.bool_],
    flat_index: npt.NDArray[np.int64],
) -> tuple[F64, F64]:
    """Net thread force per node from precomputed edge strain (B, E) and unit (B, E, 3).

    Returns force (B, N, 3) and tension (B, E); tension is exactly zero on ruptured
    (not alive) edges.
    """
    tension = np.where(alive, law.tension(strain, web.area), 0.0)
    force = scatter_edge_forces(tension[..., None] * unit, web, flat_index)
    return force, tension


def internal_forces(
    pos: F64,
    web: Web,
    law: MaterialLaw,
    alive: npt.NDArray[np.bool_],
    flat_index: npt.NDArray[np.int64],
) -> tuple[F64, F64, F64]:
    """Net thread force on every node.

    pos (B, N, 3), alive (B, E). Returns force (B, N, 3), strain (B, E) and tension
    (B, E); tension is exactly zero on ruptured (not alive) edges.
    """
    strain, _, unit = edge_strain(pos, web)
    force, tension = forces_from_strain(strain, unit, web, law, alive, flat_index)
    return force, strain, tension


def total_energy(
    pos: F64,
    vel: F64,
    web: Web,
    law: MaterialLaw,
    alive: npt.NDArray[np.bool_],
    payload: F64,
    gravity: float = GRAVITY,
) -> F64:
    """Kinetic + elastic + gravitational energy [J] per rollout, shape (B,)."""
    mass = web.node_mass[None, :] + payload
    kinetic = 0.5 * np.sum(mass * np.einsum("bnc,bnc->bn", vel, vel), axis=1)
    strain, _, _ = edge_strain(pos, web)
    elastic = np.sum(np.where(alive, law.energy(strain, web.area, web.rest_length), 0.0), axis=1)
    potential = gravity * np.sum(mass * pos[:, :, 2], axis=1)
    return kinetic + elastic + potential


@dataclass
class State:
    """Mutable integrator state for a batch: the only stateful object, kept local."""

    pos: F64                           # (B, N, 3)
    vel: F64                           # (B, N, 3)
    alive: npt.NDArray[np.bool_]       # (B, E)
    payload: F64                       # (B, N) extra point mass on each node [kg]


def step(state: State, web: Web, law: MaterialLaw, cfg: SimConfig,
         flat_index: npt.NDArray[np.int64]) -> F64:
    """Advance one integrator step in place; returns the pre-step strain (B, E)."""
    strain, _, unit = edge_strain(state.pos, web)
    state.alive &= strain <= law.failure_strain
    force, _ = forces_from_strain(strain, unit, web, law, state.alive, flat_index)
    mass = web.node_mass[None, :] + state.payload
    acc = force / mass[..., None]
    acc[..., 2] -= cfg.gravity
    drag = 1.0 / (1.0 + cfg.damping * cfg.dt * web.node_mass[None, :] / mass)
    vel = (state.vel + cfg.dt * acc) * drag[..., None]
    vel[:, web.pinned] = 0.0
    state.vel = vel
    state.pos = state.pos + cfg.dt * vel
    return strain


def initial_state(web: Web, batch: int) -> State:
    """Batch of webs at the tension-free planar rest state."""
    return State(
        pos=np.repeat(web.rest_pos[None], batch, axis=0).astype(np.float64),
        vel=np.zeros((batch, web.n_nodes, 3)),
        alive=np.ones((batch, web.n_edges), dtype=bool),
        payload=np.zeros((batch, web.n_nodes)),
    )


def settle(
    web: Web, law: MaterialLaw, cfg: SimConfig, n_steps: int, record: bool = False
) -> tuple[State, F64, F64]:
    """Run ``n_steps`` under gravity from rest, no load (gate C2 and pre-drop state).

    Returns the final single-rollout state, and if ``record`` the per-step total energy
    (n_steps,) and max free-node speed (n_steps,), each measured after the step.
    """
    state = initial_state(web, 1)
    idx = scatter_index(web, 1)
    energy = np.zeros(n_steps if record else 0)
    speed = np.zeros(n_steps if record else 0)
    for s in range(n_steps):
        step(state, web, law, cfg, idx)
        if record:
            energy[s] = total_energy(state.pos, state.vel, web, law, state.alive,
                                     state.payload, cfg.gravity)[0]
            speed[s] = np.sqrt(np.einsum("nc,nc->n", state.vel[0], state.vel[0])).max()
    return state, energy, speed


# ------------------------------------------------------------- gates C2 / C3

C2_STEPS: int = 2000
C2_SPEED_FACTOR: float = 1e-4       # max speed < factor * web_radius / dt
C2_ENERGY_WINDOW: int = 500
C2_ENERGY_RTOL: float = 1e-6
C2_SPEED_WINDOW: int = 100


def gate_c2_stats(web: Web, law: MaterialLaw, cfg: SimConfig) -> dict[str, float | bool]:
    """Settle 2000 steps under gravity from rest; measure speed and energy monotonicity."""
    _, energy, speed = settle(web, law, cfg, C2_STEPS, record=True)
    speed_limit = C2_SPEED_FACTOR * web.radius / cfg.dt
    tail = energy[-C2_ENERGY_WINDOW:]
    rel_increase = np.diff(tail) / np.abs(tail[:-1])
    max_speed = float(speed[-C2_SPEED_WINDOW:].max())
    return {
        "max_speed": max_speed,
        "speed_limit": float(speed_limit),
        "max_rel_energy_increase": float(rel_increase.max()),
        "final_energy": float(energy[-1]),
        "pass": bool(max_speed < speed_limit and rel_increase.max() <= C2_ENERGY_RTOL),
    }


def reference_forces(pos: F64, web: Web, law: MaterialLaw,
                     alive: npt.NDArray[np.bool_]) -> F64:
    """Independent force sum over surviving edges only, for gate C3. pos (N, 3)."""
    keep = np.flatnonzero(alive)
    e = web.edges[keep]
    d = pos[e[:, 1]] - pos[e[:, 0]]
    length = np.linalg.norm(d, axis=1)
    strain = length / web.rest_length[keep] - 1.0
    t = law.tension(strain[None], web.area[keep])[0]
    f = (t / length)[:, None] * d
    out = np.zeros_like(pos)
    np.add.at(out, e[:, 0], f)
    np.add.at(out, e[:, 1], -f)
    return out


def gate_c3_stats(
    web: Web, law: MaterialLaw, cfg: SimConfig, settled: "State", cases: Sequence["LoadCase"]
) -> dict[str, int | float | bool]:
    """Rupture discipline at every integrator step of ``len(cases)`` drop rollouts.

    Checks: (1) no surviving edge has strain above failure after the rupture update;
    (2) no edge ever un-ruptures; (3) ruptured edges carry exactly zero tension, and at
    every frame boundary the batched node forces equal an independent sum over the
    surviving edges only (max abs difference reported).
    """
    b = len(cases)
    state = State(
        pos=np.repeat(settled.pos, b, axis=0), vel=np.repeat(settled.vel, b, axis=0),
        alive=np.repeat(settled.alive, b, axis=0), payload=np.repeat(settled.payload, b, axis=0),
    )
    for row, case in enumerate(cases):
        case.apply(state, row, web, cfg.gravity)
    idx = scatter_index(web, b)
    over_fail = unrupture = nonzero_tension = 0
    max_force_diff = 0.0
    max_force_scale = 0.0
    n_steps = (cfg.n_frames - 1) * cfg.substeps
    for k in range(n_steps):
        prev_alive = state.alive.copy()
        strain = step(state, web, law, cfg, idx)
        over_fail += int(np.sum(state.alive & (strain > law.failure_strain)))
        unrupture += int(np.sum(~prev_alive & state.alive))
        if (k + 1) % cfg.substeps == 0:
            force, _, tension = internal_forces(state.pos, web, law, state.alive, idx)
            nonzero_tension += int(np.sum(tension[~state.alive] != 0.0))
            for r in range(b):
                ref = reference_forces(state.pos[r], web, law, state.alive[r])
                max_force_diff = max(max_force_diff, float(np.abs(force[r] - ref).max()))
                max_force_scale = max(max_force_scale, float(np.abs(ref).max()))
    n_ruptured = int(np.sum(~state.alive))
    rel = max_force_diff / max_force_scale if max_force_scale > 0 else 0.0
    return {
        "rollouts": b,
        "steps": n_steps,
        "rollouts_ruptured": int(np.sum(~state.alive.all(axis=1))),
        "edges_ruptured": n_ruptured,
        "alive_over_failure": over_fail,
        "unruptured_events": unrupture,
        "ruptured_nonzero_tension": nonzero_tension,
        "force_rel_diff_vs_reference": rel,
        "pass": bool(n_ruptured > 0 and over_fail == 0 and unrupture == 0
                     and nonzero_tension == 0 and rel < 1e-9),
    }


# ----------------------------------------------------------------- load cases


@dataclass(frozen=True)
class DropConfig:
    mass: float          # [kg]
    height: float        # [m] fall height above the landing node
    landing_node: int


class LoadCase(Protocol):
    """A load applied at frame 0 to a settled web."""

    def apply(self, state: State, row: int, web: Web, gravity: float) -> None:
        """Modify row ``row`` of ``state`` in place to start the load."""
        ...

    def descriptor(self) -> npt.NDArray[np.float32]:
        """The contract's ``drop`` vector, shape (3,)."""
        ...


@dataclass(frozen=True)
class DropCase:
    config: DropConfig

    def apply(self, state: State, row: int, web: Web, gravity: float) -> None:
        c = self.config
        if web.pinned[c.landing_node]:
            raise ValueError("cannot land on a pinned node")
        v0 = np.array([0.0, 0.0, -np.sqrt(2.0 * gravity * c.height)])
        m_node = web.node_mass[c.landing_node] + state.payload[row, c.landing_node]
        v_node = state.vel[row, c.landing_node]
        state.vel[row, c.landing_node] = (m_node * v_node + c.mass * v0) / (m_node + c.mass)
        state.payload[row, c.landing_node] += c.mass

    def descriptor(self) -> npt.NDArray[np.float32]:
        c = self.config
        out = np.array([c.mass, c.height, c.landing_node], dtype=np.float32)
        assert out.shape == (len(DROP_FIELDS),)
        return out


_LOAD_CASES = {"drop": DropCase}


def make_load_case(kind: str, config: DropConfig) -> LoadCase:
    """Factory for load cases. Only ``drop`` exists in the MVP."""
    try:
        builder = _LOAD_CASES[kind]
    except KeyError:
        raise ValueError(f"unknown load case {kind!r}; known: {sorted(_LOAD_CASES)}")
    return builder(config)


# ------------------------------------------------------------------- rollouts


@dataclass(frozen=True)
class Rollouts:
    """A batch of recorded rollouts, float64 internally; cast on write."""

    pos: F64                               # (B, T, N, 3)
    vel: F64                               # (B, T, N, 3)
    strain: F64                            # (B, T, E)
    ruptured: npt.NDArray[np.bool_]        # (B, T, E)
    first_rupture: npt.NDArray[np.int64]   # (B,)


def simulate(
    web: Web,
    law: MaterialLaw,
    cfg: SimConfig,
    settled: State,
    cases: Sequence[LoadCase],
    record: bool = True,
) -> Rollouts:
    """Run one rollout per load case from a settled single-rollout state.

    With ``record=False`` only ``first_rupture`` is meaningful (frame arrays are empty);
    used by calibration to avoid allocating frames.
    """
    b, t = len(cases), cfg.n_frames
    state = State(
        pos=np.repeat(settled.pos, b, axis=0),
        vel=np.repeat(settled.vel, b, axis=0),
        alive=np.repeat(settled.alive, b, axis=0),
        payload=np.repeat(settled.payload, b, axis=0),
    )
    for row, case in enumerate(cases):
        case.apply(state, row, web, cfg.gravity)
    idx = scatter_index(web, b)

    shape_n = (b, t, web.n_nodes, 3) if record else (b, 0, web.n_nodes, 3)
    shape_e = (b, t, web.n_edges) if record else (b, 0, web.n_edges)
    pos, vel = np.zeros(shape_n), np.zeros(shape_n)
    strain_rec, rupt_rec = np.zeros(shape_e), np.zeros(shape_e, dtype=bool)
    first = np.full(b, -1, dtype=np.int64)
    fail = law.failure_strain

    for f in range(t):
        if f > 0:
            for _ in range(cfg.substeps):
                step(state, web, law, cfg, idx)
        strain, _, _ = edge_strain(state.pos, web)
        state.alive &= strain <= fail
        any_rupt = ~state.alive.all(axis=1)
        first = np.where((first < 0) & any_rupt, f, first)
        if record:
            pos[:, f], vel[:, f] = state.pos, state.vel
            strain_rec[:, f], rupt_rec[:, f] = strain, ~state.alive
    return Rollouts(pos, vel, strain_rec, rupt_rec, first)
