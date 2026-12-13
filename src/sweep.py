"""Stage 1 driver: gates A-F, calibration (E) and the rollout sweep (F).

Run one stage at a time from the repo root::

    python src/sweep.py A      # geometry
    python src/sweep.py B      # material law
    python src/sweep.py D      # silk properties (before C: C picks dt from silks.json)
    python src/sweep.py C      # integrator gates C1-C3, writes sim params
    python src/sweep.py E      # calibration
    python src/sweep.py F      # sweep, 384 rollouts

Every stage appends its measured gate values to the run log (logs/run_log.md) and exits non-zero on a
failed gate that has no fallback. A ``BLOCKED:`` line halts the pipeline.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace

import numpy as np

from contract import (
    BLOCKED_PREFIX, CALIBRATION_JSON, ELASTIC_FALLBACK_FLAG, HELDOUT_DIR, N_CASES,
    N_ROLLOUTS, ROLLOUT_DIR, TRAIN_DIR, T_FRAMES, append_run_log, parse_rollout_filename,
    rollout_filename, run_log_text, utc_stamp, validate_rollout,
)
from materials import (
    LawParams, MaterialLaw, PROPERTY_COLUMNS, SD_COLUMNS, MIN_DISTINCT_MATERIALS,
    analytic_tension, build_silk_entries, check_schema, deduplicate_materials,
    gate_d2_problems, gate_d_problems, law_vector, load_property_table, load_silks,
    make_material_law, select_silks, silk_law_params, write_silks,
)
from simulate import (
    DropConfig, SimConfig, State, gate_c2_stats, gate_c3_stats, make_load_case, settle,
    simulate, stable_dt_bound,
)
from web import (
    Web, WebConfig, build_web, gate_a_stats, landing_nodes, positions_from_rest_lengths,
    topology_hash, write_web_json,
)

log = logging.getLogger("stage1")


@dataclass(frozen=True)
class Stage1Config:
    """Every stage-1 knob, constructed once and passed down."""

    web: WebConfig = WebConfig()
    dt_safety: float = 0.5            # dt = safety * stability bound of the stiffest silk
    frame_dt: float = 5.0e-4          # [s] between recorded frames (120 frames = 60 ms)
    damping: float = 2000.0           # thread drag rate [1/s]
    settle_steps: int = 60_000        # pre-drop settle under gravity
    base_height: float = 0.05         # [m]
    mass_range: tuple[float, float] = (1.0e-8, 1.0e-2)   # [kg], log-bisection bounds
    max_search_iter: int = 12
    calib_window: tuple[int, int] = (30, 90)
    calib_band: tuple[float, float] = (0.40, 0.70)
    gate_e_window: tuple[int, int] = (20, 110)
    gate_e_band: tuple[float, float] = (0.30, 0.80)
    mass_factor: float = 1.4
    height_factor: float = 1.5
    fallback_widen: float = 4.0
    c3_mass: float = 1.0e-3           # [kg], heavy enough to rupture every silk
    workers: int = 4
    wide_mass_factor: float = 1.4     # extra cases: existing masses x 1.4 ...
    wide_height: float = 0.10         # ... at this height [m]
    gate_b_rtol: float = 1e-9
    gate_c1_tol: float = 1e-6         # times web_radius


CFG = Stage1Config()
CALIB_CASES: int = 4   # the grid stage E constructs and gates; the dataset has N_CASES


# ----------------------------------------------------------------- utilities


def log_gate(name: str, measured: str, outcome: str) -> None:
    line = f"- {utc_stamp()} **{name}** — {measured} — **{outcome}**"
    append_run_log(line)
    log.info(line)


def block(reason: str) -> None:
    append_run_log(f"- {utc_stamp()} {BLOCKED_PREFIX} {reason}")
    log.error("BLOCKED: %s", reason)
    sys.exit(2)


def require_not_blocked() -> None:
    if BLOCKED_PREFIX in run_log_text():
        log.error("the run log contains a BLOCKED line; refusing to continue")
        sys.exit(2)


def load_calibration() -> dict:
    return json.loads(CALIBRATION_JSON.read_text(encoding="utf-8")) if CALIBRATION_JSON.exists() else {}


def save_calibration(update: dict) -> None:
    data = load_calibration()
    data.update(update)
    CALIBRATION_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8", newline="\n")


def law_kind() -> str:
    return "elastic" if ELASTIC_FALLBACK_FLAG in run_log_text() else "piecewise"


def silk_laws(kind: str | None = None) -> list[tuple[dict, MaterialLaw]]:
    kind = kind or law_kind()
    return [(e, make_material_law(kind, silk_law_params(e))) for e in load_silks()]


def make_sim_config(web: Web, dt_scale: float = 1.0, damping_scale: float = 1.0) -> SimConfig:
    """dt chosen on the stiffest silk in silks.json, rounded down to divide frame_dt."""
    max_mod = max(law.max_tangent_modulus() for _, law in silk_laws("piecewise"))
    dt_target = CFG.dt_safety * dt_scale * stable_dt_bound(web, max_mod)
    substeps = int(np.ceil(CFG.frame_dt / dt_target))
    return SimConfig(dt=CFG.frame_dt / substeps, substeps=substeps,
                     damping=CFG.damping * damping_scale)


def sim_config_from_file() -> SimConfig:
    s = load_calibration()["sim"]
    return SimConfig(dt=s["dt"], substeps=s["substeps"], damping=s["damping"])


def median_stiffness_silk(silks: Sequence[dict]) -> dict:
    """Lower median of E1 among training silks (ties break on silk id)."""
    train = sorted((e for e in silks if not e["heldout"]), key=lambda e: (e["E1"], e["id"]))
    return train[(len(train) - 1) // 2]


def drop_grid(mass: float) -> list[tuple[float, float]]:
    """The 4 cases: (mass, height) for case index 0..3."""
    masses = (mass, CFG.mass_factor * mass)
    heights = (CFG.base_height, CFG.height_factor * CFG.base_height)
    grid = [(m, h) for m in masses for h in heights]
    assert len(grid) == CALIB_CASES
    return grid


def in_window(frames: np.ndarray, window: tuple[int, int]) -> np.ndarray:
    return (frames >= window[0]) & (frames <= window[1])


# ------------------------------------------------------------------ stage A


def stage_a() -> None:
    web = build_web(CFG.web)
    s = gate_a_stats(web)
    ok = 100 <= s["nodes"] <= 200 and s["reachable"] == s["nodes"] and s["rim_pinned"] == 8 == s["rim_nodes"]
    write_web_json(web)
    log_gate("Gate A (geometry)",
             f"nodes={s['nodes']} (need 100-200), edges={s['edges']}, reachable from hub="
             f"{s['reachable']}/{s['nodes']}, rim pinned={s['rim_pinned']}/{s['rim_nodes']}, "
             f"planar z=0: {s['planar']}, topology hash {topology_hash(web)[:12]}",
             "PASS" if ok else "FAIL")
    if not ok:
        block("gate A failed (geometry) and has no fallback")


# ------------------------------------------------------------------ stage B


def gate_b_samples(p: LawParams) -> np.ndarray:
    """20 strains: 5 slack, 5 elastic, 5 post-yield, 5 beyond failure."""
    ey, ef = p.yield_strain, p.failure_strain
    return np.concatenate([
        np.linspace(-0.05, 0.0, 5),
        np.linspace(ey * 0.05, ey, 5),
        np.linspace(ey + 0.05 * (ef - ey), ef, 5),
        np.linspace(ef * 1.0001, ef * 2.0, 5),
    ])


def gate_b_max_error(p: LawParams, area: float = 1.2566e-11) -> tuple[float, int]:
    """Max relative error of the vectorised law vs the scalar analytic law; zero-force
    samples must be exactly zero (counted in the second return value if not)."""
    law = make_material_law("piecewise", p)
    eps = gate_b_samples(p)
    got = law.tension(eps[None, :], np.full(eps.shape, area))[0]
    ref = np.array([analytic_tension(float(e), area, p) for e in eps])
    nz = ref != 0.0
    rel = float(np.max(np.abs(got[nz] - ref[nz]) / np.abs(ref[nz])))
    zero_violations = int(np.sum(got[~nz] != 0.0))
    return rel, zero_violations


def stage_b() -> None:
    p = LawParams(E1=10.0, yield_strain=0.03, E2=2.5, failure_strain=0.25)
    rel, zero_bad = gate_b_max_error(p)
    ok = rel < CFG.gate_b_rtol and zero_bad == 0
    log_gate("Gate B (material law)",
             f"synthetic edge E1=10 GPa ey=0.03 E2=2.5 GPa ef=0.25, 20 strains over 4 regimes: "
             f"max rel error={rel:.3e} (need <1e-9), nonzero force in zero regimes={zero_bad}",
             "PASS" if ok else "FAIL")
    if not ok:
        block("gate B failed (material law) and has no fallback")


# ------------------------------------------------------------------ stage D


def stage_d() -> None:
    try:
        df = load_property_table()
    except FileNotFoundError:
        block("missing data/raw/silkome_masp.csv")
    append_run_log([
        f"- {utc_stamp()} Property table data/raw/silkome_masp.csv: {len(df)} rows, "
        f"{len(df.columns)} columns: {', '.join(df.columns)}",
    ])
    problems = check_schema(df)
    log_gate("Gate D0 (schema)",
             f"required {', '.join(PROPERTY_COLUMNS + SD_COLUMNS)}: "
             + ("all present and numeric" if not problems else "; ".join(problems)),
             "PASS" if not problems else "FAIL")
    if problems:
        block(f"unrecognised property-table schema; columns: {', '.join(df.columns)}")

    dd = deduplicate_materials(df)
    m = dd.materials
    n_mat = len(m)
    ok1 = n_mat >= MIN_DISTINCT_MATERIALS
    log_gate("Gate D1 (dedupe by material)",
             f"{dd.rows_in} rows -> {dd.rows_non_null} with all 4 properties -> {n_mat} distinct "
             f"(strength, strain, E, toughness) tuples (need >=20)",
             "PASS" if ok1 else "FAIL")
    if not ok1:
        block("too few distinct materials")
    append_run_log("  - representatives (source_row: idv, species, rows sharing tuple): "
                   + "; ".join(f"{int(r.source_row)}: idv {r.idv}, {r.genus} {r.species}, x{int(r.group_size)}"
                               for r in m.itertuples()))

    sel = select_silks(m)
    entries = build_silk_entries(m, sel)
    write_silks(entries)
    d2 = gate_d2_problems(entries)
    log_gate("Gate D2 (holdout distinctness)",
             f"12 selected tuples distinct; held-out "
             + ", ".join(f"{e['id']} ({e['species']}, strength {e['measured']['strength']}, "
                         f"strain {e['measured']['strain']}%)" for e in entries if e["heldout"])
             + " share no tuple with any training silk"
             if not d2 else "; ".join(d2),
             "PASS" if not d2 else "FAIL")
    if d2:
        block("gate D2 failed: held-out silk not distinct from training silks")

    dprob = gate_d_problems(entries)
    rows = [f"  - {e['id']}{' [HELDOUT]' if e['heldout'] else ''}: row {e['source_row']}, idv {e['idv']}, "
            f"{e['species']}; E1={e['E1']:.3g} GPa, ey={e['yield_strain']:.4f}, E2={e['E2']:.3g} GPa, "
            f"ef={e['failure_strain']:.3f}; toughness model err {100 * e['conversion']['toughness_rel_error']:.1f}%"
            f"{' (yield clipped)' if e['conversion']['clip_active'] else ''}"
            for e in entries]
    n_clip = sum(e["conversion"]["clip_active"] for e in entries)
    log_gate("Gate D (silks.json)",
             f"{len(entries)} silks, {sum(e['heldout'] for e in entries)} held out, no NaN law params, "
             f"failure>yield for all; yield clip active on {n_clip}/12 (bilinear approximation)"
             if not dprob else "; ".join(dprob),
             "PASS" if not dprob else "FAIL")
    append_run_log(rows)
    if dprob:
        block("gate D failed (silks.json)")


# ------------------------------------------------------------------ stage C


def stage_c() -> None:
    web = build_web(CFG.web)
    rebuilt = positions_from_rest_lengths(web)
    c1 = float(np.abs(rebuilt - web.rest_pos).max())
    ok1 = c1 < CFG.gate_c1_tol * web.radius
    log_gate("Gate C1 (rest round trip)",
             f"max displacement={c1:.3e} m (need <{CFG.gate_c1_tol * web.radius:.1e} m)",
             "PASS" if ok1 else "FAIL")
    if not ok1:
        block("gate C1 failed (rest round trip) and has no fallback")

    kind = "piecewise"
    attempts = [("default", 1.0, 1.0), ("default, 2nd attempt", 1.0, 1.0),
                ("fallback: dt/2, damping x1.5", 0.5, 1.5)]
    sim = None
    for label, dt_s, damp_s in attempts:
        sim = make_sim_config(web, dt_s, damp_s)
        stats = [(e["id"], gate_c2_stats(web, law, sim)) for e, law in silk_laws("piecewise")]
        ok = all(s["pass"] for _, s in stats)
        worst_speed = max(s["max_speed"] / s["speed_limit"] for _, s in stats)
        worst_energy = max(s["max_rel_energy_increase"] for _, s in stats)
        log_gate(f"Gate C2 (settle, {label})",
                 f"dt={sim.dt:.4e} s ({sim.substeps} steps/frame), damping={sim.damping:g}/s, all 12 silks, "
                 f"2000 steps: worst max speed final 100 steps = {worst_speed:.3e} of limit "
                 f"(limit {stats[0][1]['speed_limit']:.3g} m/s); worst rel energy increase final 500 "
                 f"steps = {worst_energy:.3e} (need <=1e-6)",
                 "PASS" if ok else "FAIL")
        if ok:
            break
    else:
        kind = "elastic"
        append_run_log(f"- {utc_stamp()} {ELASTIC_FALLBACK_FLAG} (gate C2 failed after fallback; "
                       "E2=E1, failure_strain=inf, no rupture)")
    assert sim is not None
    save_calibration({"sim": {**asdict(sim), "frame_dt": sim.frame_dt, "law_kind": kind,
                              "topology_hash": topology_hash(web)}})

    if kind == "elastic":
        log_gate("Gate C3 (rupture discipline)", "skipped: elastic-only fallback has no rupture", "SKIPPED")
        return
    silks = load_silks()
    med = median_stiffness_silk(silks)
    law = make_material_law(kind, silk_law_params(med))
    settled, _, _ = settle(web, law, sim, CFG.settle_steps)
    cases = [make_load_case("drop", DropConfig(CFG.c3_mass, CFG.height_factor * CFG.base_height, int(n)))
             for n in landing_nodes(web)]
    s = gate_c3_stats(web, law, sim, settled, cases)
    log_gate("Gate C3 (rupture discipline)",
             f"{med['id']} (median-stiffness training silk), {s['rollouts']} drops of {CFG.c3_mass * 1e3:g} g, "
             f"{s['steps']} steps each: {s['rollouts_ruptured']}/{s['rollouts']} ruptured "
             f"({s['edges_ruptured']} edges); alive edges over failure={s['alive_over_failure']}, "
             f"un-rupture events={s['unruptured_events']}, ruptured edges with nonzero tension="
             f"{s['ruptured_nonzero_tension']}, force rel diff vs surviving-edges reference="
             f"{s['force_rel_diff_vs_reference']:.2e}",
             "PASS" if s["pass"] else "FAIL")
    if not s["pass"]:
        block("gate C3 failed (rupture discipline) and has no fallback")


# ------------------------------------------------------------------ stage E


def _first_ruptures(silk: dict, kind: str, sim: SimConfig, cases_spec: list[tuple[float, float, int]],
                    record: bool = False):
    """Settle a silk and run the given (mass, height, node) drops; worker entry point."""
    web = build_web(CFG.web)
    law = make_material_law(kind, silk_law_params(silk))
    settled, _, _ = settle(web, law, sim, CFG.settle_steps)
    cases = [make_load_case("drop", DropConfig(m, h, n)) for m, h, n in cases_spec]
    return settled, simulate(web, law, sim, settled, cases, record=record)


def calib_fraction(web: Web, law: MaterialLaw, sim: SimConfig, settled: State, mass: float,
                   nodes: Sequence[int]) -> tuple[float, list[int]]:
    cases = [make_load_case("drop", DropConfig(mass, CFG.base_height, int(n))) for n in nodes]
    fr = simulate(web, law, sim, settled, cases, record=False).first_rupture
    return float(np.mean(in_window(fr, CFG.calib_window))), fr.tolist()


def search_mass(silk: dict, kind: str, sim: SimConfig, nodes: Sequence[int],
                lo: float, hi: float) -> tuple[float, float, list[dict]]:
    """Log-bisection on mass. Returns (mass, fraction, history). Accepts the first mass
    whose in-window fraction is inside the band; else the closest one seen."""
    history: list[dict] = []
    best = None
    band_lo, band_hi = CFG.calib_band
    web = build_web(CFG.web)
    law = make_material_law(kind, silk_law_params(silk))
    settled, _, _ = settle(web, law, sim, CFG.settle_steps)
    for it in range(CFG.max_search_iter):
        mass = float(np.sqrt(lo * hi))
        frac, frames = calib_fraction(web, law, sim, settled, mass, nodes)
        history.append({"iter": it, "mass": mass, "fraction": frac, "first_rupture": frames})
        log.info("calibration iter %d mass %.4e fraction %.3f %s", it, mass, frac, frames)
        dist = 0.0 if band_lo <= frac <= band_hi else min(abs(frac - band_lo), abs(frac - band_hi))
        if best is None or dist < best[2]:
            best = (mass, frac, dist)
        if dist == 0.0:
            break
        # Too few in window: either nothing ruptures (mass too small) or ruptures fall
        # after the window. Both are fixed by more mass; too many -> less mass.
        if frac < band_lo:
            lo = mass
        else:
            hi = mass
    assert best is not None
    return best[0], best[1], history


def run_grid(kind: str, sim: SimConfig, mass: float, record: bool = False) -> dict[str, list[list[int]]]:
    """first_rupture for every silk, as [node][case] lists, run in parallel by silk."""
    web = build_web(CFG.web)
    nodes = landing_nodes(web)
    spec = [(m, h, int(n)) for n in nodes for (m, h) in drop_grid(mass)]
    silks = load_silks()
    out: dict[str, list[list[int]]] = {}
    with ProcessPoolExecutor(max_workers=CFG.workers) as pool:
        futs = {e["id"]: pool.submit(_grid_worker, e, kind, sim, spec) for e in silks}
        for sid, fut in futs.items():
            fr = fut.result()
            out[sid] = np.asarray(fr).reshape(len(nodes), CALIB_CASES).tolist()
    return out


def _grid_worker(silk: dict, kind: str, sim: SimConfig, spec: list) -> list[int]:
    _, r = _first_ruptures(silk, kind, sim, spec)
    return r.first_rupture.tolist()


def stage_e() -> None:
    require_not_blocked()
    t0 = time.perf_counter()
    sim = sim_config_from_file()
    kind = load_calibration()["sim"]["law_kind"]
    web = build_web(CFG.web)
    nodes = landing_nodes(web)
    silks = load_silks()
    med = median_stiffness_silk(silks)
    lo, hi = CFG.mass_range

    attempts = [("default", lo, hi), ("fallback: mass range widened 4x", lo / CFG.fallback_widen,
                                      hi * CFG.fallback_widen)]
    candidates = []
    for label, a, b in attempts:
        mass, frac, hist = search_mass(med, kind, sim, nodes, a, b)
        ok_cal = CFG.calib_band[0] <= frac <= CFG.calib_band[1]
        log_gate(f"Calibration search ({label})",
                 f"{med['id']} (median-stiffness training silk, E1={med['E1']} GPa), height "
                 f"{CFG.base_height} m, mass range [{a:.1e}, {b:.1e}] kg, {len(hist)} iterations: "
                 f"mass={mass:.4e} kg, fraction of 8 landing nodes with first rupture in frames "
                 f"[30, 90] = {frac:.3f} (need 0.40-0.70)",
                 "IN BAND" if ok_cal else "OUT OF BAND")
        grid = run_grid(kind, sim, mass)
        pooled = np.array([v for s in grid.values() for row in s for v in row])
        frac_e = float(np.mean(in_window(pooled, CFG.gate_e_window)))
        ok_e = CFG.gate_e_band[0] <= frac_e <= CFG.gate_e_band[1]
        candidates.append({"label": label, "mass": mass, "calib_fraction": frac, "history": hist,
                           "grid_first_rupture": grid, "gate_e_fraction": frac_e,
                           "any_rupture_fraction": float(np.mean(pooled >= 0))})
        log_gate(f"Gate E (calibrated grid, {label})",
                 f"masses {mass:.4e}/{CFG.mass_factor * mass:.4e} kg x heights {CFG.base_height}/"
                 f"{CFG.height_factor * CFG.base_height:.3f} m, pooled 12 silks x 8 nodes x 4 cases = "
                 f"{pooled.size}: fraction with first_rupture in [20, 110] = {frac_e:.3f} "
                 f"(need 0.30-0.80); any rupture {np.mean(pooled >= 0):.3f}",
                 "PASS" if ok_e else "FAIL")
        if ok_e:
            break
    chosen = next((c for c in candidates if CFG.gate_e_band[0] <= c["gate_e_fraction"] <= CFG.gate_e_band[1]),
                  None)
    fallback = None
    if chosen is None:
        def gap(c: dict) -> float:
            f = c["gate_e_fraction"]
            return max(CFG.gate_e_band[0] - f, f - CFG.gate_e_band[1], 0.0)
        chosen = min(candidates, key=gap)
        fallback = f"FALLBACK: calibration-out-of-band (achieved fraction {chosen['gate_e_fraction']:.3f})"
        append_run_log(f"- {utc_stamp()} {fallback}")

    grid = drop_grid(chosen["mass"])
    save_calibration({
        "calibration_silk": med["id"],
        "base_height": CFG.base_height,
        "mass": chosen["mass"],
        "grid": [{"case": i, "mass": m, "height": h} for i, (m, h) in enumerate(grid)],
        "landing_nodes": nodes.tolist(),
        "calib_window": list(CFG.calib_window),
        "calib_band": list(CFG.calib_band),
        "calib_fraction": chosen["calib_fraction"],
        "search_history": chosen["history"],
        "gate_e_window": list(CFG.gate_e_window),
        "gate_e_band": list(CFG.gate_e_band),
        "gate_e_fraction": chosen["gate_e_fraction"],
        "any_rupture_fraction": chosen["any_rupture_fraction"],
        "grid_first_rupture": chosen["grid_first_rupture"],
        "fallback": fallback,
        "attempts": [{k: c[k] for k in ("label", "mass", "calib_fraction", "gate_e_fraction")}
                     for c in candidates],
        "stage_e_wall_s": time.perf_counter() - t0,
    })
    append_run_log(f"- {utc_stamp()} Stage E wall time {time.perf_counter() - t0:.0f} s")


# ------------------------------------------------------------------ stage F


def _sweep_worker(silk: dict, kind: str, sim: SimConfig, grid: list[tuple[float, float]]) -> dict:
    """Simulate and write one silk's rollouts (8 nodes x len(grid) cases). Returns stats."""
    t0 = time.perf_counter()
    web = build_web(CFG.web)
    nodes = landing_nodes(web)
    spec = [(m, h, int(n)) for n in nodes for (m, h) in grid]
    _, r = _first_ruptures(silk, kind, sim, spec, record=True)
    out_dir = HELDOUT_DIR if silk["heldout"] else TRAIN_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    material = law_vector(silk_law_params(silk))
    fail = float(silk["failure_strain"]) if kind == "piecewise" else np.inf
    over = 0
    for b, (m, h, n) in enumerate(spec):
        case = b % len(grid)
        arrays = {
            "pos": r.pos[b].astype(np.float32),
            "vel": r.vel[b].astype(np.float32),
            "strain": r.strain[b].astype(np.float32),
            "ruptured": r.ruptured[b].copy(),
            "material": material,
            "drop": make_load_case("drop", DropConfig(m, h, n)).descriptor(),
            "first_rupture": np.int32(r.first_rupture[b]),
        }
        over += int(np.sum((r.strain[b] > fail) & ~r.ruptured[b]))
        errs = validate_rollout(arrays, web.n_nodes, web.n_edges)
        if errs:
            raise RuntimeError(f"{silk['id']} node {n} case {case}: {errs}")
        np.savez_compressed(out_dir / rollout_filename(silk["id"], n, case), **arrays)
    return {"id": silk["id"], "first_rupture": r.first_rupture.tolist(), "over_failure_unruptured": over,
            "wall_s": time.perf_counter() - t0, "topology_hash": topology_hash(web)}


def gate_f_stats() -> dict:
    """Re-read every rollout from disk and check the contract."""
    silks = {e["id"]: e for e in load_silks()}
    web_info = json.loads((ROLLOUT_DIR.parent / "web.json").read_text(encoding="utf-8"))
    n_nodes, n_edges = web_info["n_nodes"], web_info["n_edges"]
    files = sorted(TRAIN_DIR.glob("*.npz")) + sorted(HELDOUT_DIR.glob("*.npz"))
    bad: list[str] = []
    heldout_in_train = [f.name for f in TRAIN_DIR.glob("*.npz")
                        if silks[parse_rollout_filename(f.name)[0]]["heldout"]]
    train_in_heldout = [f.name for f in HELDOUT_DIR.glob("*.npz")
                        if not silks[parse_rollout_filename(f.name)[0]]["heldout"]]
    edge_counts: set[int] = set()
    for f in files:
        with np.load(f) as z:
            arrays = {k: z[k] for k in z.files}
        errs = validate_rollout(arrays, n_nodes, n_edges)
        edge_counts.add(int(arrays["strain"].shape[1]))
        if errs:
            bad.append(f"{f.name}: {errs}")
    return {"files": len(files), "train_files": len(list(TRAIN_DIR.glob('*.npz'))),
            "heldout_files": len(list(HELDOUT_DIR.glob('*.npz'))), "contract_failures": bad,
            "edge_counts": sorted(edge_counts), "heldout_in_train": heldout_in_train,
            "train_in_heldout": train_in_heldout}


def stage_f() -> None:
    require_not_blocked()
    t0 = time.perf_counter()
    cal = load_calibration()
    sim = sim_config_from_file()
    kind = cal["sim"]["law_kind"]
    for d in (TRAIN_DIR, HELDOUT_DIR):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.npz"):
            f.unlink()
    silks = load_silks()
    grid = [(float(g["mass"]), float(g["height"])) for g in sorted(cal["grid"], key=lambda g: g["case"])]
    if len(grid) != N_CASES:
        block(f"calibration.json grid has {len(grid)} cases, contract expects {N_CASES}")
    with ProcessPoolExecutor(max_workers=CFG.workers) as pool:
        results = list(pool.map(_sweep_worker, silks, [kind] * len(silks), [sim] * len(silks),
                                [grid] * len(silks)))
    hashes = {r["topology_hash"] for r in results}
    # The calibrated cases 0-3 must reproduce the stage-E grid run exactly.
    mismatch = [r["id"] for r in results
                if np.asarray(r["first_rupture"]).reshape(-1, N_CASES)[:, :CALIB_CASES].tolist()
                != cal["grid_first_rupture"][r["id"]]]
    over = sum(r["over_failure_unruptured"] for r in results)
    s = gate_f_stats()
    ok = (s["files"] == N_ROLLOUTS and not s["contract_failures"] and len(s["edge_counts"]) == 1
          and not s["heldout_in_train"] and not s["train_in_heldout"] and hashes == {cal["sim"]["topology_hash"]}
          and not mismatch and over == 0)
    wall = time.perf_counter() - t0
    log_gate("Gate F (sweep)",
             f"{s['files']} files (need {N_ROLLOUTS}; train {s['train_files']}, heldout {s['heldout_files']}); "
             f"contract failures={len(s['contract_failures'])}; edge counts={s['edge_counts']}; topology "
             f"hashes={len(hashes)} (matches web.json: {hashes == {cal['sim']['topology_hash']}}); "
             f"held-out silk files under rollouts/train/ = {len(s['heldout_in_train'])} (need 0); "
             f"unruptured edges over failure strain at any frame = {over}; cases 0-3 first_rupture identical to "
             f"gate-E grid run: {not mismatch}; max per-silk wall {max(r['wall_s'] for r in results):.0f} s for "
             f"{8 * N_CASES} rollouts ({max(r['wall_s'] for r in results) / (8 * N_CASES):.1f} s/rollout amortised)",
             "PASS" if ok else "FAIL")
    append_run_log(f"- {utc_stamp()} Stage F wall time {wall:.0f} s")
    if not ok:
        if s["heldout_in_train"]:
            block("gate F failed: held-out silk rollouts found under rollouts/train/")
        block(f"gate F failed: {s['contract_failures'][:3]} mismatch={mismatch} over={over}")


def widen_grid() -> None:
    """Append the two heavier cases (existing masses x 1.4 at 0.10 m) to calibration.json.

    Leaves the four calibrated cases, the mass and the search history untouched and
    re-runs nothing. Idempotent: a second call checks the 6-case grid and returns.
    """
    cal = load_calibration()
    grid = sorted(cal["grid"], key=lambda g: g["case"])
    base = grid[:CALIB_CASES]
    expected_base = [{"case": i, "mass": m, "height": h} for i, (m, h) in enumerate(drop_grid(cal["mass"]))]
    if base != expected_base:
        block("calibration.json calibrated cases differ from the stage-E construction")
    masses = sorted({g["mass"] for g in base})
    extra = [{"case": CALIB_CASES + k, "mass": m * CFG.wide_mass_factor, "height": CFG.wide_height}
             for k, m in enumerate(masses)]
    if len(grid) == N_CASES and grid[CALIB_CASES:] == extra:
        log.info("grid already widened")
        return
    if len(grid) != CALIB_CASES:
        block(f"unexpected grid length {len(grid)} in calibration.json")
    save_calibration({"grid": base + extra, "grid_widened": {
        "when": utc_stamp(), "added_cases": extra,
        "reason": "requested before stage 2: two heavier cases, existing masses x1.4 at 0.10 m; "
                  "material selection and calibration search not re-run"}})
    append_run_log(f"- {utc_stamp()} Grid widened (requested before stage 2): added case 4 = "
                   f"{extra[0]['mass']:.4e} kg @ 0.10 m, case 5 = {extra[1]['mass']:.4e} kg @ 0.10 m; cases 0-3, "
                   f"mass and search history unchanged; contract N_CASES 4 -> 6 (576 rollouts). "
                   f"silks.json / web.json not rewritten.")


def stage_e_recheck() -> None:
    """Re-measure gate E from the rollouts on disk (all N_CASES cases)."""
    require_not_blocked()
    cal = load_calibration()
    silks = load_silks()
    by_silk: dict[str, list[int]] = {e["id"]: [] for e in silks}
    by_case: dict[int, list[int]] = {}
    for f in sorted(TRAIN_DIR.glob("*.npz")) + sorted(HELDOUT_DIR.glob("*.npz")):
        sid, _, case = parse_rollout_filename(f.name)
        with np.load(f) as z:
            fr = int(z["first_rupture"])
        by_silk[sid].append(fr)
        by_case.setdefault(case, []).append(fr)
    pooled = np.array([v for vs in by_silk.values() for v in vs])
    frac = float(np.mean(in_window(pooled, CFG.gate_e_window)))
    any_rupt = float(np.mean(pooled >= 0))
    per_silk = {sid: {"ruptured": int(np.sum(np.array(v) >= 0)), "rollouts": len(v),
                      "any_rupture_fraction": float(np.mean(np.array(v) >= 0)),
                      "heldout": next(e["heldout"] for e in silks if e["id"] == sid)}
                for sid, v in by_silk.items()}
    per_case = {str(c): {"any_rupture_fraction": float(np.mean(np.array(v) >= 0)),
                         "in_window_fraction": float(np.mean(in_window(np.array(v), CFG.gate_e_window)))}
                for c, v in sorted(by_case.items())}
    lo, hi = CFG.gate_e_band
    above = frac > hi
    ok = frac >= lo
    save_calibration({"gate_e_recheck": {
        "when": utc_stamp(), "cases": N_CASES, "rollouts": int(pooled.size), "fraction": frac,
        "window": list(CFG.gate_e_window), "band": [lo, hi], "any_rupture_fraction": any_rupt,
        "upper_band_exceeded_accepted": bool(above), "per_silk": per_silk, "per_case": per_case}})
    outcome = "FAIL" if not ok else ("PASS (above 0.80 upper band; accepted as instructed, no recalibration)"
                                     if above else "PASS")
    log_gate("Gate E (re-check, 6-case grid)",
             f"pooled {pooled.size} rollouts: fraction with first_rupture in [20, 110] = {frac:.3f} "
             f"(need >=0.30; upper 0.80 waived for the widened grid); any rupture {any_rupt:.3f}; per case any "
             f"rupture " + ", ".join(f"c{c} {v['any_rupture_fraction']:.3f}" for c, v in per_case.items())
             + "; per silk ruptured/48: " + ", ".join(
                 f"{sid}{'*' if v['heldout'] else ''} {v['ruptured']}" for sid, v in per_silk.items())
             + " (* held out)", outcome)
    if not ok:
        block(f"gate E re-check: rupture fraction {frac:.3f} below 0.30 on the widened grid")


STAGES = {"A": stage_a, "B": stage_b, "C": stage_c, "D": stage_d, "E": stage_e, "F": stage_f,
          "widen": widen_grid, "E-recheck": stage_e_recheck}


def main(argv: Sequence[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if len(argv) != 1 or argv[0] not in STAGES:
        sys.exit(f"usage: python src/sweep.py {{{','.join(STAGES)}}}")
    require_not_blocked()
    STAGES[argv[0]]()


if __name__ == "__main__":
    main(sys.argv[1:])
