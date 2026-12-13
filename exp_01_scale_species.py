"""Experiment 1: can a world model conditioned on spidroin sequence beat a shuffled control on unseen species?

    python exp_01_scale_species.py                 # curate, simulate, train, evaluate, write results
    python exp_01_scale_species.py --write-only    # redraw figures from saved results and checkpoints
    python exp_01_scale_species.py --help          # every input and output path is a flag

Design.

  * 120 species are sampled (seeded) from the Silkome MaSp table. Each species keeps one measured
    property tuple (the row with the smallest summed SD), converted to the bilinear thread law by
    ``materials.convert_properties``. 15 species are held out completely: no species, property tuple
    or sequence crosses the split.
  * Each species gets 5 drops (landing node x drop case, seeded) from the 8 x 6 grid in
    ``data/calibration.json``. The time step is half the stability bound of the stiffest silk in
    the set, so it is recomputed for every set of silks.
  * Sequence arm: frozen ESM-2 8M, mean-pooled over residues and averaged over the species'
    sequences that share its property tuple, then projected to 8 dimensions.
    Shuffled control: the same vectors deranged across training species. Three seeds each.
    Oracle arm: the same model given the true law parameters (one seed, for reference).

Decision rule, fixed before training: the sequence arm wins only if, on the unseen species, every one
of its seeds beats every control seed on first-break timing error, trajectory-mean position error and
trajectory-mean strain error.

The world model, its training loop and metrics come from ``run_experiment.py`` and ``src/``.
Experiments 2 and 3 import this file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import run_experiment as rx  # noqa: E402
from contract import (  # noqa: E402
    CALIBRATION_JSON, T_FRAMES, WEB_JSON, parse_rollout_filename, rollout_filename, utc_stamp, validate_rollout,
)
from evaluate import strided_frames  # noqa: E402
from materials import PROPERTY_COLUMNS, ROUND_DECIMALS, SD_COLUMNS, convert_properties, law_vector, LawParams  # noqa: E402
from train import Dataset, TrainConfig, fit_normaliser, make_splits  # noqa: E402

log = logging.getLogger("exp1")

SEED = 0
N_SPECIES = 120
N_TEST_SPECIES = 15
DROPS_PER_SPECIES = 5
SEEDS = (0, 1, 2)
WORKERS = 4


@dataclass(frozen=True)
class Paths:
    """Where the experiments read their inputs and write their outputs. Every field is a command-line flag."""

    masp_table: Path    # CSV snapshot of lamm-mit/silkome-masp
    full_table: Path    # parquet snapshot of lamm-mit/silkome-full-idv-grouped (experiment 3 only)
    data: Path          # simulated rollouts, one sub-folder per experiment
    checkpoints: Path   # trained models, one sub-folder per experiment, plus caches
    results: Path       # JSON results and figures, one sub-folder per experiment
    log: Path           # plain-English experiment log

    def rollouts(self, experiment: str) -> Path:
        return self.data / experiment

    def models(self, experiment: str) -> Path:
        return self.checkpoints / experiment

    def out(self, experiment: str) -> Path:
        return self.results / experiment

    @property
    def cache(self) -> Path:
        return self.checkpoints / "cache"


def add_path_args(ap: argparse.ArgumentParser) -> None:
    """The path flags shared by all three experiments; defaults are relative to the repository root."""
    ap.add_argument("--masp-table", type=Path, default=ROOT / "data" / "raw" / "silkome_masp.csv",
                    help="CSV snapshot of lamm-mit/silkome-masp (see README)")
    ap.add_argument("--full-table", type=Path, default=ROOT / "data" / "raw" / "silkome_full_idv_grouped.parquet",
                    help="parquet snapshot of lamm-mit/silkome-full-idv-grouped (experiment 3)")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sim", help="simulated rollouts")
    ap.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints", help="models and caches")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results", help="JSON results and figures")
    ap.add_argument("--log-file", type=Path, default=ROOT / "logs" / "sequence_experiments.md",
                    help="plain-English log of each run")
    ap.add_argument("--write-only", action="store_true", help="redraw figures from saved results and checkpoints")


def paths_from(args: argparse.Namespace) -> Paths:
    return Paths(masp_table=args.masp_table, full_table=args.full_table, data=args.data_dir,
                 checkpoints=args.checkpoint_dir, results=args.results_dir, log=args.log_file)


def frame_interval_ms() -> float:
    """Simulator frame interval in milliseconds."""
    return 1000.0 * float(json.loads(CALIBRATION_JSON.read_text(encoding="utf-8"))["sim"]["frame_dt"])


BLUE, ORANGE, GREEN, INK, INK2, GRID, NEUTRAL = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6", "#9a9a9a"

CLEAN_WIN_RULE = (
    "a sequence-conditioned model cleanly beats the shuffled control only if, on the unseen species, every one of "
    "its three seeds is better than every one of the control's three seeds on all three of: first-break timing "
    "error (ms, over unseen rollouts that break), position error averaged over the open-loop trajectory (5 to 55 "
    "ms, fraction of web radius) and strain error averaged over the same trajectory (intact threads).")


def note(log_file: Path, text: str) -> None:
    """Append a paragraph of plain English to the experiment log, and echo it to the console."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if not log_file.exists():
        log_file.write_text("# Sequence-to-web experiments\n\n", encoding="utf-8", newline="\n")
    with log_file.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(text.rstrip("\n") + "\n\n")
    log.info(text)


# ------------------------------------------------------------------ species curation


def species_table(table: Path) -> "pd.DataFrame":  # noqa: F821
    """Complete rows (four properties + sequence) of the MaSp table, with a species key per row."""
    import pandas as pd

    if not table.exists():
        raise FileNotFoundError(f"{table}: take a snapshot of lamm-mit/silkome-masp first (see README)")
    df = pd.read_csv(table)
    d = df.dropna(subset=list(PROPERTY_COLUMNS) + ["sequence"]).copy()
    d["source_row"] = d.index.astype(int)
    d["species_key"] = d["genus"].astype(str) + " " + d["species"].astype(str)
    d["tuple"] = d[list(PROPERTY_COLUMNS)].round(ROUND_DECIMALS).apply(tuple, axis=1)
    d["sd_sum"] = d[list(SD_COLUMNS)].sum(axis=1, skipna=False).fillna(np.inf)
    d["sequence"] = d["sequence"].astype(str).str.upper()
    return d


def curate_species(d) -> dict:
    """One material per species: the property tuple of its smallest-summed-SD row, with every sequence of
    that species that shares the tuple. Sample N_SPECIES, hold out N_TEST_SPECIES, both seeded."""
    species = []
    for key, g in d.groupby("species_key", sort=True):
        rep = g.sort_values(["sd_sum", "source_row"], kind="mergesort").iloc[0]
        seqs = sorted(set(g.loc[g["tuple"] == rep["tuple"], "sequence"]))
        conv = convert_properties(rep["strength"], rep["strain"], rep["E"], rep["toughness"])
        species.append({"species": key, "family": str(rep["family"]), "source_row": int(rep["source_row"]),
                        "idv": int(rep["idv"]), "measured": {c: float(rep[c]) for c in PROPERTY_COLUMNS},
                        "tuple": list(rep["tuple"]), "n_sequences": len(seqs), "sequences": seqs,
                        "E1": conv.law.E1, "yield_strain": conv.law.yield_strain, "E2": conv.law.E2,
                        "failure_strain": conv.law.failure_strain})
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(species), N_SPECIES, replace=False).tolist())
    chosen = [species[i] for i in pick]
    test_pos = set(np.random.default_rng(SEED + 1).choice(N_SPECIES, N_TEST_SPECIES, replace=False).tolist())
    for i, s in enumerate(chosen):
        s["id"] = f"sp{i:03d}"
        s["heldout"] = i in test_pos
    train = [s for s in chosen if not s["heldout"]]
    test = [s for s in chosen if s["heldout"]]
    # Zero leakage at species level: no species, property tuple or sequence crosses the split.
    assert not {s["species"] for s in train} & {s["species"] for s in test}
    assert not {tuple(s["tuple"]) for s in train} & {tuple(s["tuple"]) for s in test}
    assert not {q for s in train for q in s["sequences"]} & {q for s in test for q in s["sequences"]}
    drop_rng = np.random.default_rng(SEED + 2)
    for s in chosen:
        combos = drop_rng.choice(48, DROPS_PER_SPECIES, replace=False)
        s["drops"] = [[int(c // 6), int(c % 6)] for c in sorted(combos)]   # (landing-node slot, case)
    return {"eligible_species": len(species), "rows_complete": int(len(d)), "species": chosen}


# ------------------------------------------------------------------------ simulation


def sim_config_for(silks: list[dict]):
    """Time step for this set of silks: 0.5 x the stability bound of the stiffest, dividing the frame."""
    from simulate import SimConfig, stable_dt_bound
    from sweep import CFG
    from web import build_web
    web = build_web(CFG.web)
    max_mod = max(max(s["E1"], s["E2"]) for s in silks) * 1e9
    target = CFG.dt_safety * stable_dt_bound(web, max_mod)
    sub = int(np.ceil(CFG.frame_dt / target))
    return SimConfig(dt=CFG.frame_dt / sub, substeps=sub, damping=CFG.damping)


def _simulate_species(s: dict, sim, landing: list[int], grid: list[tuple[float, float]], out_dir: Path) -> dict:
    """Worker: settle this species' web and run its drops; write contract-format rollouts to out_dir."""
    from simulate import DropConfig, make_load_case
    from sweep import _first_ruptures
    from web import build_web
    from sweep import CFG
    t0 = time.perf_counter()
    web = build_web(CFG.web)
    spec = [(grid[c][0], grid[c][1], landing[n]) for n, c in s["drops"]]
    _, r = _first_ruptures(s, "piecewise", sim, spec, record=True)
    material = law_vector(LawParams(E1=s["E1"], yield_strain=s["yield_strain"], E2=s["E2"],
                                    failure_strain=s["failure_strain"]))
    for b, ((n, c), (m, h, node)) in enumerate(zip(s["drops"], spec)):
        arrays = {"pos": r.pos[b].astype(np.float32), "vel": r.vel[b].astype(np.float32),
                  "strain": r.strain[b].astype(np.float32), "ruptured": r.ruptured[b].copy(),
                  "material": material, "drop": make_load_case("drop", DropConfig(m, h, node)).descriptor(),
                  "first_rupture": np.int32(r.first_rupture[b])}
        errs = validate_rollout(arrays, web.n_nodes, web.n_edges)
        if errs:
            raise RuntimeError(f"{s['id']}: {errs}")
        np.savez_compressed(out_dir / rollout_filename(s["id"], node, c), **arrays)
    return {"id": s["id"], "wall_s": time.perf_counter() - t0, "first_rupture": r.first_rupture.tolist()}


def simulate_all(species: list[dict], rollouts: Path) -> dict:
    """Simulate every species whose rollouts are not all in `rollouts` yet."""
    cal = json.loads(CALIBRATION_JSON.read_text(encoding="utf-8"))
    landing = list(cal["landing_nodes"])
    grid = [(g["mass"], g["height"]) for g in sorted(cal["grid"], key=lambda g: g["case"])]
    sim = sim_config_for(species)
    rollouts.mkdir(parents=True, exist_ok=True)
    todo = [s for s in species if not all((rollouts / rollout_filename(s["id"], landing[n], c)).exists()
                                          for n, c in s["drops"])]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for k, res in enumerate(pool.map(_simulate_species, todo, [sim] * len(todo), [landing] * len(todo),
                                         [grid] * len(todo), [rollouts] * len(todo))):
            if (k + 1) % 20 == 0:
                log.info("simulated %d / %d species", k + 1, len(todo))
    return {"dt": sim.dt, "substeps": sim.substeps, "damping": sim.damping, "species_simulated_now": len(todo),
            "wall_min": (time.perf_counter() - t0) / 60.0, "landing_nodes": landing}


# --------------------------------------------------------------------- dataset


def load_rollout_dataset(rollouts: Path, cache: Path) -> Dataset:
    """Feature memmap over every rollout in `rollouts` (same layout as train.load_dataset), cached by content."""
    files = sorted(rollouts.glob("*.npz"))
    web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    n, e = web["n_nodes"], web["n_edges"]
    h = hashlib.sha256("".join(f"{f.name}:{f.stat().st_size}" for f in files).encode()).hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    feat_path, meta_path = cache / f"features_{h}.npy", cache / f"meta_{h}.npz"
    if not (feat_path.exists() and meta_path.exists()):
        mm = np.lib.format.open_memmap(feat_path.with_suffix(".tmp.npy"), mode="w+", dtype=np.float32,
                                       shape=(len(files), T_FRAMES, 6 * n + e))
        mats, drops, frs = [], [], []
        for i, f in enumerate(files):
            with np.load(f) as z:
                strain = np.where(z["ruptured"], 0.0, z["strain"]).astype(np.float32)
                mm[i] = np.concatenate([z["pos"].reshape(T_FRAMES, -1), z["vel"].reshape(T_FRAMES, -1), strain], 1)
                mats.append(z["material"]); drops.append(z["drop"]); frs.append(int(z["first_rupture"]))
        mm.flush()
        del mm
        feat_path.with_suffix(".tmp.npy").replace(feat_path)
        np.savez(meta_path, files=np.array([f.name for f in files]), material=np.array(mats),
                 drop=np.array(drops), first_rupture=np.array(frs))
    meta = np.load(meta_path)
    names = [str(s) for s in meta["files"]]
    parsed = [parse_rollout_filename(s) for s in names]
    return Dataset(files=tuple(names), silk=np.array([p[0] for p in parsed]), node=np.array([p[1] for p in parsed]),
                   case=np.array([p[2] for p in parsed]), material=meta["material"].astype(np.float64),
                   drop=meta["drop"].astype(np.float64), first_rupture=meta["first_rupture"].astype(np.int64),
                   features=np.load(feat_path, mmap_mode="r"), n_nodes=n, n_edges=e)


def esm_embeddings(sequences: list[str], cache_file: Path) -> dict[str, np.ndarray]:
    """Frozen ESM-2 8M, final layer, mean over residues; cached by sequence. Sequences over the 1022-residue
    context are embedded in 1022-residue chunks and averaged weighted by residue count."""
    cache: dict[str, np.ndarray] = {}
    if cache_file.exists():
        with np.load(cache_file) as z:
            keys = [str(k) for k in z["keys"]]
            cache = dict(zip(keys, z["vectors"]))
    todo = sorted({s for s in sequences} - set(cache))
    if todo:
        import esm
        model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
        model.eval()
        convert = alphabet.get_batch_converter()
        with torch.no_grad():
            for k, s in enumerate(todo):
                parts, weights = [], []
                for i in range(0, len(s), 1022):
                    chunk = s[i:i + 1022]
                    _, _, toks = convert([("s", chunk)])
                    rep = model(toks, repr_layers=[6])["representations"][6][0, 1:len(chunk) + 1]
                    parts.append(rep.mean(0).numpy().astype(np.float64)); weights.append(len(chunk))
                cache[s] = np.average(np.stack(parts), axis=0, weights=weights)
                if (k + 1) % 200 == 0:
                    log.info("embedded %d / %d sequences", k + 1, len(todo))
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(cache)
        np.savez(cache_file, keys=np.array(keys), vectors=np.stack([cache[k] for k in keys]))
    return {s: cache[s] for s in sequences}


def material_rows(ds: Dataset, by_species: dict[str, np.ndarray], train_ids: list[str],
                  assignment: dict[str, str]) -> np.ndarray:
    """(R, D) standardised per-species vector for every rollout; standardised on training species only.
    `assignment` maps a species id to the species whose vector it receives (the shuffled control)."""
    tm = np.stack([by_species[s] for s in train_ids])
    mu, sd = tm.mean(0), np.maximum(tm.std(0), 1e-3)
    return np.stack([(by_species[assignment.get(s, s)] - mu) / sd for s in ds.silk]).astype(np.float32)


# ------------------------------------------------------------------ evaluation


def truth_for(ds: Dataset, rows: np.ndarray, rollouts: Path) -> dict[str, np.ndarray]:
    fr = strided_frames(rx.STRIDE)
    pos, strain, rupt = [], [], []
    for r in rows:
        with np.load(rollouts / ds.files[r]) as z:
            pos.append(z["pos"][fr].astype(np.float64)); strain.append(z["strain"][fr].astype(np.float64))
            rupt.append(z["ruptured"][fr])
    return {"pos": np.stack(pos), "strain": np.stack(strain), "ruptured": np.stack(rupt),
            "first_rupture": ds.first_rupture[rows]}


def summarise(held: dict) -> dict:
    """The three clean-win metrics for one model on the unseen species."""
    return {"first_break_mae_ms": held["first_break_mae_ms"],
            "position_traj_mean": float(np.mean(held["position_rmse_over_radius"][1:])),
            "strain_traj_mean": float(np.mean(held["strain_rmse"][1:])), "auc": held["auc"]}


def clean_win(seq: list[dict], ctl: list[dict]) -> dict:
    out = {}
    for k in ("first_break_mae_ms", "position_traj_mean", "strain_traj_mean"):
        s, c = [x[k] for x in seq], [x[k] for x in ctl]
        out[k] = {"sequence": s, "control": c, "sequence_beats_on_every_seed": bool(max(s) < min(c)),
                  "control_beats_on_every_seed": bool(max(c) < min(s))}
    out["clean_win"] = all(v["sequence_beats_on_every_seed"] for v in out.values() if isinstance(v, dict))
    return out


def run_arms(tag: str, ds: Dataset, splits: dict, inputs: dict[str, np.ndarray], seeds: dict[str, tuple[int, ...]],
             frame_ms: float, rollouts: Path, models: Path, log_file: Path) -> dict:
    """Train and evaluate each arm (name -> per-rollout material input) for its seeds; models go to `models`."""
    rx.OUT_DIR = models
    web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    norm = fit_normaliser(ds, splits["train"])
    truth = truth_for(ds, splits["test"], rollouts)
    tr = ds.first_rupture[splits["train"]]
    baseline = float(tr[tr >= 0].mean())
    res = {"reference": rx.reference_curves(truth, web["web_radius"]), "baseline_first_break_frame": baseline,
           "arms": {}, "training": []}
    for seed in max(seeds.values(), key=len):
        for arm, x in inputs.items():
            if seed not in seeds[arm]:
                continue
            summ = rx.train_world_model(arm, ds, norm, splits, x, seed)
            res["training"].append(summ)
            model = rx.load_sequence_model(ds, arm, seed)
            pred = rx.open_loop_rollout(model, norm, ds, splits["test"], x[splits["test"]])
            held = rx.unseen_species_error(pred, truth, web, baseline, frame_ms)
            vp = rx.open_loop_rollout(model, norm, ds, splits["val"], x[splits["val"]])
            val = rx.timing_metrics(ds.first_rupture[splits["val"]], vp["pred_first_rupture"], vp["event_prob"],
                                    baseline, frame_ms)
            res["arms"].setdefault(arm, []).append({"seed": seed, "held_out": held, "val": val,
                                                    "summary": summarise(held)})
            s = summarise(held)
            note(log_file, f"{tag}: trained the {arm} model, seed {seed}, in {summ['wall_min']:.1f} min (validation latent "
                 f"loss {summ['ratio_to_copy_previous']:.3f} of copy-previous). On the unseen species its first-break "
                 f"error is {s['first_break_mae_ms']:.2f} ms over {held['n_break']} breaking rollouts (guessing the "
                 f"average gives {held['mean_predictor_mae_ms']:.2f} ms), trajectory-mean position error "
                 f"{s['position_traj_mean']:.4f} of the web radius, trajectory-mean strain error "
                 f"{s['strain_traj_mean']:.4f}, AUC {s['auc']:.3f}. On new drops onto training species its "
                 f"first-break error is {val['first_break_mae_ms']:.2f} ms (n={val['n_break']}).")
    return res


# --------------------------------------------------------------------- figures


def draw_error_curves(res: dict, path: Path, title: str, frame_ms: float, n_test: int,
                      arms: tuple[tuple[str, str, str], ...]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = np.asarray(strided_frames(rx.STRIDE)) * frame_ms
    ref = res["reference"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=200)
    specs = [("position_rmse_over_radius", "hold_first_frame_position", "copy_previous_frame_position",
              "Node position error / web radius", "a  Where the nodes are"),
             ("strain_rmse", "hold_first_frame_strain", "copy_previous_frame_strain",
              "Thread strain error (RMSE, intact threads)", "b  How far the threads stretch")]
    sl = slice(1, None)
    for ax, (key, hold, prev, ylab, sub) in zip(axes, specs):
        for arm, color, name in arms:
            runs = np.array([r["held_out"][key] for r in res["arms"][arm]])
            if len(runs) > 1:
                ax.fill_between(ms[sl], runs.min(0)[sl], runs.max(0)[sl], color=color, alpha=0.16, linewidth=0)
            ax.plot(ms[sl], runs.mean(0)[sl], color=color, lw=2.0, marker="o", ms=4,
                    label=f"{name} ({'mean, band = 3 seeds' if len(runs) > 1 else '1 seed'})")
        ax.plot(ms[sl], np.asarray(ref[hold])[sl], color=NEUTRAL, lw=1.6, ls="--", label="Hold first frame")
        ax.plot(ms[sl], np.asarray(ref[prev])[sl], color=INK2, lw=1.6, ls=":", label="Copy the true previous frame")
        ax.set_yscale("log")
        ax.set_xlabel("Time after contact (ms)", color=INK)
        ax.set_ylabel(ylab, color=INK)
        ax.set_title(sub, loc="left", fontsize=11, color=INK, weight="bold")
        ax.grid(True, which="major", color=GRID, lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"{title}\nPrediction error over time, predicting from the moment of impact alone "
                 f"({n_test} drops on unseen species, 5 ms steps)", fontsize=12, color=INK, y=0.985, linespacing=1.5)
    fig.tight_layout(rect=(0, 0.11, 1, 0.955))
    fig.savefig(path)
    plt.close(fig)


def draw_comparison(ds: Dataset, splits: dict, arms: tuple[tuple[str, str], ...], inputs: dict[str, np.ndarray],
                    species: dict[str, dict], frame_ms: float, path: Path, headline: str, rollouts: Path,
                    models: Path) -> dict:
    """Simulator vs the named arms (seed 0) on one unseen-species rollout, four timepoints."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from render import BG, MUTED, STRAIN_RAMP, TEXT, WIDTH_PT, RenderConfig, projector

    rx.OUT_DIR = models
    web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    norm = fit_normaliser(ds, splits["train"])
    test = splits["test"]
    fr_all = ds.first_rupture[test]
    breaking = np.flatnonzero(fr_all >= 0)
    med = float(np.median(fr_all[breaking]))
    pick = int(breaking[np.argmin(np.abs(fr_all[breaking] - med) + 1e-6 * breaking)])
    row = test[pick:pick + 1]
    fr = int(fr_all[pick])
    sp = species[str(ds.silk[row[0]])]
    frames = strided_frames(rx.STRIDE)
    before = max(10, (fr // 10) * 10 if fr % 10 else fr - 10)
    times = sorted({10, before, min((fr // 10 + 1) * 10, int(frames[-1])), int(frames[-1])})
    truth = truth_for(ds, row, rollouts)
    edges, rest, mid = np.asarray(web["edges"]), np.asarray(web["rest_length"]), np.asarray(web["material_id"])
    fail = float(sp["failure_strain"])
    panels = [("Simulator", f"first thread breaks\nat frame {fr} ({fr * frame_ms:.1f} ms)", truth["pos"][0],
               truth["strain"][0], truth["ruptured"][0])]
    for arm, title in arms:
        model = rx.load_sequence_model(ds, arm, 0)
        p = rx.open_loop_rollout(model, norm, ds, row, inputs[arm][row])
        strain = rx.edge_strain(p["pos"][0], edges, rest)
        pf = float(p["pred_first_rupture"][0])
        nt = (f"countdown says first break\nat frame {pf:.0f} ({pf * frame_ms:.1f} ms)" if pf < T_FRAMES
              else "countdown never reaches zero:\nsays the web holds")
        panels.append((title, nt, p["pos"][0], strain, np.maximum.accumulate(strain > fail, axis=0)))
    proj = projector(RenderConfig())
    pts = np.concatenate([(pp[2][[t // 10 for t in times]].reshape(-1, 3)) @ proj.T for pp in panels])
    pad = 0.06 * (pts.max(0) - pts.min(0))
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    nr = len(panels)
    fig = plt.figure(figsize=(17, 3.75 * nr), dpi=200, facecolor=BG)
    top, bottom = 1 - 0.42 / nr, 0.6 / nr
    gs = fig.add_gridspec(nr, len(times), left=0.17, right=0.995, top=top, bottom=bottom, wspace=0.02, hspace=0.06)
    landing = int(ds.drop[row[0], 2])
    for i, (title, nt, pos, strain, gone) in enumerate(panels):
        for j, t in enumerate(times):
            s = t // 10
            ax = fig.add_subplot(gs[i, j])
            ax.set_facecolor(BG); ax.set_axis_off()
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
            vis = ~gone[s]
            p2 = pos[s] @ proj.T
            seg = np.stack([p2[edges[:, 0]], p2[edges[:, 1]]], axis=1)[vis]
            ax.add_collection(LineCollection(seg, colors=STRAIN_RAMP(np.clip(strain[s] / fail, 0, 1)[vis]),
                                             linewidths=[0.9 * WIDTH_PT[int(m)] for m in mid[vis]], capstyle="round"))
            ax.plot(*p2[landing], "o", ms=4.5, color="#f2f2f2", zorder=5)
            n_gone = int(gone[s].sum())
            ax.text(0.02, 0.02, f"{n_gone} thread{'s' if n_gone != 1 else ''} gone" if n_gone else "all threads intact",
                    transform=ax.transAxes, color=MUTED, fontsize=8.5)
            if i == 0:
                ax.set_title(f"{t * frame_ms:.0f} ms after contact (frame {t})\n"
                             f"{'after' if t > fr else 'before'} first break", color=TEXT, fontsize=11, pad=6)
        yc = top - (i + 0.5) * (top - bottom) / nr
        fig.text(0.008, yc + 0.012 * 3 / nr, title.replace(" (", "\n("), color=TEXT, fontsize=12, weight="bold",
                 va="center")
        fig.text(0.008, yc - 0.03 * 3 / nr, nt, color=MUTED, fontsize=8.8, va="top")
    fig.suptitle(f"{headline}\nUnseen species: {sp['species']} ({sp['id']}). Drop of {ds.drop[row[0], 0] * 1e3:.3f} g "
                 f"from {ds.drop[row[0], 1] * 100:.1f} cm onto node {landing}", color=TEXT, fontsize=13,
                 y=1 - 0.06 / nr)
    cax = fig.add_axes((0.40, 0.33 / nr, 0.34, 0.05 / nr))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=STRAIN_RAMP), cax=cax, orientation="horizontal")
    cb.set_label(f"thread strain / this silk's failure strain ({fail:.3f}), same scale in every panel", color=TEXT,
                 fontsize=9.5)
    cb.ax.tick_params(colors=TEXT, labelsize=8.5)
    cb.outline.set_edgecolor(MUTED)
    fig.text(0.17, 0.05 / nr, "Model rows: seed-0 models, node positions from the observable head rolled open-loop "
             "from the contact frame in 5 ms steps. Strain is computed from predicted positions, and a thread is drawn absent "
             "once its predicted strain has exceeded the silk's failure strain (the model has no per-thread break "
             "output). White dot: landing node.", color=MUTED, fontsize=8.3, wrap=True)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return {"rollout": Path(ds.files[row[0]]).stem, "species": sp["species"], "first_break_frame": fr, "frames": times}


# ------------------------------------------------------------------------- main


def setup(paths: Paths) -> tuple[dict, Dataset, dict, dict, float]:
    """Curate (or reload) the experiment 1 species, simulate if needed, build the dataset and the species split."""
    out = paths.out("exp1")
    meta_path = out / "species.json"
    if meta_path.exists():
        cur = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        cur = curate_species(species_table(paths.masp_table))
        out.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(cur, indent=1), encoding="utf-8", newline="\n")
    species = {s["id"]: s for s in cur["species"]}
    sim_info = simulate_all(cur["species"], paths.rollouts("exp1"))
    ds = load_rollout_dataset(paths.rollouts("exp1"), paths.cache)
    test_ids = tuple(sorted(s for s, v in species.items() if v["heldout"]))
    splits = make_splits(ds, test_ids, SEED, TrainConfig().val_fraction)
    assert not set(ds.silk[splits["train"]]) & set(test_ids) and not set(ds.silk[splits["val"]]) & set(test_ids)
    return cur, ds, splits, {"sim": sim_info, "species": species, "test_ids": test_ids}, frame_interval_ms()


def outcome(d: dict, arm: str) -> str:
    """One sentence per metric: the seed values of both arms and which, if either, wins on every seed."""
    parts = []
    for k, name in (("first_break_mae_ms", "first-break timing error (ms)"),
                    ("position_traj_mean", "trajectory-mean position error"),
                    ("strain_traj_mean", "trajectory-mean strain error")):
        v = d[k]
        verdict = (f"{arm} better on every seed" if v["sequence_beats_on_every_seed"] else
                   "control better on every seed" if v["control_beats_on_every_seed"] else "seed ranges overlap")
        parts.append(f"{name}: {arm} {', '.join(f'{x:.4g}' for x in v['sequence'])}; control "
                     f"{', '.join(f'{x:.4g}' for x in v['control'])} ({verdict})")
    return ("WIN for the " + arm + " arm. " if d["clean_win"] else "no win. ") + "; ".join(parts)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    args = ap.parse_args()
    paths = paths_from(args)
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    if not args.write_only:
        note(paths.log, f"## Experiment 1: 105 training species ({utc_stamp()})\n\nDoes a world model conditioned on "
             f"spidroin sequence beat the shuffled-sequence control on unseen species? Rule fixed before any "
             f"result: {CLEAN_WIN_RULE}")
    cur, ds, splits, info, fms = setup(paths)
    species, test_ids = info["species"], info["test_ids"]
    train_ids = sorted(set(ds.silk[splits["train"]].tolist()))
    out = paths.out("exp1")
    res_path = out / "results.json"
    esm_cache = paths.cache / "esm_embeddings.npz"
    by_species = {sid: np.mean(list(esm_embeddings(s["sequences"], esm_cache).values()), axis=0)
                  for sid, s in species.items()}
    law = {sid: np.array([s["E1"], s["yield_strain"], s["E2"], s["failure_strain"]]) for sid, s in species.items()}
    shuffle = rx.shuffled_assignment(train_ids, SEED)
    inputs = {"sequence": material_rows(ds, by_species, train_ids, {}),
              "control": material_rows(ds, by_species, train_ids, shuffle),
              "law_parameters": material_rows(ds, law, train_ids, {})}
    assert np.array_equal(inputs["sequence"][splits["test"]], inputs["control"][splits["test"]])
    if not args.write_only:
        brk = ds.first_rupture >= 0
        note(paths.log, f"Data: {cur['rows_complete']} complete table rows cover {cur['eligible_species']} species; "
             f"{N_SPECIES} were sampled (seed {SEED}) and {N_TEST_SPECIES} of them held out completely (no species, "
             f"property tuple or sequence crosses the split). Training species: {len(train_ids)}, with "
             f"{splits['train'].size} training and {splits['val'].size} validation rollouts; unseen species: "
             f"{len(test_ids)}, with {splits['test'].size} rollouts. {int(brk.sum())} of {brk.size} rollouts break a "
             f"thread within 60 ms ({int(brk[splits['test']].sum())} of the unseen ones). The time step for this set "
             f"of silks is {info['sim']['dt']:.3e} s ({info['sim']['substeps']} steps per frame). Simulation took "
             f"{info['sim']['wall_min']:.1f} min. Each species' sequence representation is the mean ESM-2 8M "
             f"embedding of its {sum(s['n_sequences'] for s in species.values())} sequences in total "
             f"({np.mean([s['n_sequences'] for s in species.values()]):.1f} per species on average), projected to "
             f"{rx.PROJECTED_DIM} dimensions. Held-out species: "
             + ", ".join(species[s]["species"] for s in test_ids) + ".")
        res = run_arms("exp1", ds, splits, inputs, {"sequence": SEEDS, "control": SEEDS, "law_parameters": (0,)},
                       fms, paths.rollouts("exp1"), paths.models("exp1"), paths.log)
        res.update({"setup": {k: v for k, v in info["sim"].items()}, "test_species": [species[s]["species"] for s in test_ids],
                    "n_train": int(splits["train"].size), "n_val": int(splits["val"].size),
                    "n_test": int(splits["test"].size), "shuffle": shuffle, "rule": CLEAN_WIN_RULE,
                    "wall_min": (time.perf_counter() - t0) / 60.0})
        res["decision"] = clean_win([r["summary"] for r in res["arms"]["sequence"]],
                                    [r["summary"] for r in res["arms"]["control"]])
        out.mkdir(parents=True, exist_ok=True)
        res_path.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    draw_error_curves(res, out / "rollout_error_curve.png", "Experiment 1, 105 training species",
                      fms, res["n_test"], (("sequence", BLUE, "Sequence-conditioned"),
                                           ("control", ORANGE, "Shuffled control"),
                                           ("law_parameters", GREEN, "True law parameters")))
    res["comparison_figure"] = draw_comparison(
        ds, splits, (("sequence", "Sequence-conditioned model"), ("control", "Shuffled control")), inputs,
        species, fms, out / "web_impact_comparison.png", "Experiment 1: 105 training species, ESM-2 sequence input",
        paths.rollouts("exp1"), paths.models("exp1"))
    res_path.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    if not args.write_only:
        note(paths.log, "Experiment 1 outcome: " + outcome(res["decision"], "sequence")
             + f". Wall time {res['wall_min']:.0f} min.")


if __name__ == "__main__":
    main()
