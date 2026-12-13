"""Experiment 3: widen the sequence input to every spidroin class in the full Silkome table.

    python exp_03_full_silkome.py                 # curate, simulate new species, train, evaluate
    python exp_03_full_silkome.py --write-only    # redraw figures from saved results and checkpoints
    python exp_03_full_silkome.py --help          # same path flags as experiment 1

Needs experiment 1 to have run: its unseen species and their rollouts are reused.

Source: lamm-mit/silkome-full-idv-grouped (CC BY-NC 4.0), one row per measured individual (idv) with
every Silkome sequence recorded for it: MaSp1/2/3, MiSp, Flag, AcSp, AgSp, PySp, CySp and others.

What this experiment can and cannot test. The mechanical labels in that table are the same dragline-fibre
measurements as in the MaSp table; there are no measured capture-silk (flagelliform) mechanics. So the
simulated physics is still dragline silk, and what widens is the sequence input: does a species' whole
spidroin repertoire, rather than its MaSp sequences alone, let the world model beat the shuffled
control on unseen species?

Design. Experiment 1's 15 unseen species stay unseen, with the same property tuples, drops and rollouts.
Every other species in the full table with complete properties trains. Experiment 1 species whose property
tuple matches reuse their rollouts; all others are simulated with 5 drops each. A species'
representation is the mean ESM-2 8M embedding over every sequence of its chosen individual (smallest
summed SD), projected to 8 dimensions. Arms: repertoire model and its shuffled control, three seeds
each, with experiment 1's schedule and decision rule.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import exp_01_scale_species as r1
import run_experiment as rx
from contract import CALIBRATION_JSON, rollout_filename, utc_stamp
from materials import PROPERTY_COLUMNS, ROUND_DECIMALS, SD_COLUMNS, convert_properties
from train import TrainConfig, make_splits

log = logging.getLogger("exp3")


def curate_full(exp1: dict, table: Path) -> dict:
    """One individual per species from the full table, keeping experiment 1's unseen species and their physics."""
    import pandas as pd

    if not table.exists():
        raise FileNotFoundError(f"{table}: take a snapshot of lamm-mit/silkome-full-idv-grouped first (see README)")
    df = pd.read_parquet(table).dropna(subset=list(PROPERTY_COLUMNS))
    df["species_key"] = df["genus"].astype(str) + " " + df["species"].astype(str)
    df["tuple"] = df[list(PROPERTY_COLUMNS)].round(ROUND_DECIMALS).apply(tuple, axis=1)
    df["sd_sum"] = df[list(SD_COLUMNS)].sum(axis=1, skipna=False).fillna(np.inf)
    r1_by_name = {s["species"]: s for s in exp1["species"]}
    test_names = {s["species"] for s in exp1["species"] if s["heldout"]}
    test_tuples = {tuple(s["tuple"]) for s in exp1["species"] if s["heldout"]}
    species, drop_rng = [], np.random.default_rng(r1.SEED + 3)
    for key, g in df.groupby("species_key", sort=True):
        old = r1_by_name.get(key)
        if old is not None and tuple(old["tuple"]) in set(g["tuple"]):
            rep = g[g["tuple"] == tuple(old["tuple"])].sort_values(["sd_sum", "idv"]).iloc[0]   # same physics as experiment 1
        else:
            rep = g.sort_values(["sd_sum", "idv"], kind="mergesort").iloc[0]
        if key in test_names and (old is None or tuple(old["tuple"]) != rep["tuple"]):
            raise RuntimeError(f"unseen species {key} has no matching individual in the full table")
        if key not in test_names and rep["tuple"] in test_tuples:
            continue                                   # no training material may equal a test material
        conv = convert_properties(rep["strength"], rep["strain"], rep["E"], rep["toughness"])
        seqs = [str(q).upper() for q in rep["sequences"]]
        cats = [str(c) for c in rep["sequence_categories"]]
        reuse = old is not None and tuple(old["tuple"]) == rep["tuple"]
        species.append({"species": key, "idv": int(rep["idv"]), "tuple": list(rep["tuple"]),
                        "measured": {c: float(rep[c]) for c in PROPERTY_COLUMNS}, "sequences": seqs,
                        "categories": cats, "n_sequences": len(seqs), "heldout": key in test_names,
                        "E1": conv.law.E1, "yield_strain": conv.law.yield_strain, "E2": conv.law.E2,
                        "failure_strain": conv.law.failure_strain, "rung1_id": old["id"] if reuse else None,
                        "drops": old["drops"] if reuse else
                        [[int(c // 6), int(c % 6)] for c in sorted(drop_rng.choice(48, r1.DROPS_PER_SPECIES, replace=False))]})
    for i, s in enumerate(species):
        s["id"] = f"fs{i:03d}"
    tr, te = [s for s in species if not s["heldout"]], [s for s in species if s["heldout"]]
    assert len(te) == r1.N_TEST_SPECIES
    assert not {s["species"] for s in tr} & {s["species"] for s in te}
    assert not {tuple(s["tuple"]) for s in tr} & {tuple(s["tuple"]) for s in te}
    test_seqs = {q for s in te for q in s["sequences"]}
    for s in tr:                                       # a training species never carries a test sequence
        s["sequences"] = [q for q in s["sequences"] if q not in test_seqs] or s["sequences"]
    assert not {q for s in tr for q in s["sequences"]} & test_seqs
    return {"rows": int(len(df)), "species": species}


def materialise_rollouts(species: list[dict], exp1_rollouts: Path, rollouts: Path) -> dict:
    """Copy reused experiment 1 rollouts under the new ids into `rollouts`, then simulate every other species."""
    rollouts.mkdir(parents=True, exist_ok=True)
    landing = list(json.loads(CALIBRATION_JSON.read_text(encoding="utf-8"))["landing_nodes"])
    copied = 0
    for s in species:
        if s["rung1_id"] is None:
            continue
        for n, c in s["drops"]:
            dst = rollouts / rollout_filename(s["id"], landing[n], c)
            if not dst.exists():
                shutil.copy(exp1_rollouts / rollout_filename(s["rung1_id"], landing[n], c), dst)
                copied += 1
    # The time step is set over the whole experiment 3 set; species whose rollouts already exist are skipped.
    return {"copied_rollouts": copied, **r1.simulate_all(species, rollouts)}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    r1.add_path_args(ap)
    args = ap.parse_args()
    paths = r1.paths_from(args)
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    out = paths.out("exp3")
    exp1 = json.loads((paths.out("exp1") / "species.json").read_text(encoding="utf-8"))
    meta = out / "species.json"
    if meta.exists():
        cur = json.loads(meta.read_text(encoding="utf-8"))
    else:
        cur = curate_full(exp1, paths.full_table)
        out.mkdir(parents=True, exist_ok=True)
        meta.write_text(json.dumps(cur, indent=1), encoding="utf-8", newline="\n")
    species = {s["id"]: s for s in cur["species"]}
    rollouts = paths.rollouts("exp3")
    sim_info = materialise_rollouts(cur["species"], paths.rollouts("exp1"), rollouts)
    ds = r1.load_rollout_dataset(rollouts, paths.cache)
    test_ids = tuple(sorted(s for s, v in species.items() if v["heldout"]))
    splits = make_splits(ds, test_ids, r1.SEED, TrainConfig().val_fraction)
    assert not set(ds.silk[splits["train"]]) & set(test_ids)
    train_ids = sorted(set(ds.silk[splits["train"]].tolist()))
    frame_ms = r1.frame_interval_ms()
    emb = r1.esm_embeddings(sorted({q for s in species.values() for q in s["sequences"]}),
                            paths.cache / "esm_embeddings.npz")
    by_species = {sid: np.mean([emb[q] for q in s["sequences"]], axis=0) for sid, s in species.items()}
    shuffle = rx.shuffled_assignment(train_ids, r1.SEED)
    inputs = {"repertoire": r1.material_rows(ds, by_species, train_ids, {}),
              "repertoire_control": r1.material_rows(ds, by_species, train_ids, shuffle)}
    assert np.array_equal(inputs["repertoire"][splits["test"]], inputs["repertoire_control"][splits["test"]])
    res_path = out / "results.json"
    if not args.write_only:
        cats: dict[str, int] = {}
        for s in species.values():
            for c in s["categories"]:
                cats[c] = cats.get(c, 0) + 1
        new = sum(1 for s in species.values() if s["rung1_id"] is None)
        r1.note(paths.log,
                f"## Experiment 3: the whole spidroin repertoire ({utc_stamp()})\n\nThe full Silkome table "
                f"(lamm-mit/silkome-full-idv-grouped, CC BY-NC 4.0) lists every spidroin class sequenced for each "
                f"measured individual. Its mechanical labels are the same dragline-fibre measurements, so this experiment "
                f"widens the sequence input, not the range of simulated physics. Species: {len(species)} "
                f"({len(train_ids)} training, {len(test_ids)} unseen; the unseen species are experiment 1's and their "
                f"rollouts are reused). {new} species were simulated (5 drops each); the rest reuse their experiment 1 "
                f"rollouts. Rollouts: {splits['train'].size} training, {splits['val'].size} validation, "
                f"{splits['test'].size} unseen. Sequences per species: "
                f"{np.mean([s['n_sequences'] for s in species.values()]):.1f} on average; classes across the chosen "
                f"individuals: " + ", ".join(f"{k} {v}" for k, v in sorted(cats.items(), key=lambda kv: -kv[1]))
                + f". Rule unchanged: {r1.CLEAN_WIN_RULE}")
        res = r1.run_arms("exp3", ds, splits, inputs, {"repertoire": r1.SEEDS, "repertoire_control": r1.SEEDS},
                          frame_ms, rollouts, paths.models("exp3"), paths.log)
        res.update({"sim": sim_info, "n_species": len(species), "n_train_species": len(train_ids),
                    "n_test": int(splits["test"].size), "n_train": int(splits["train"].size),
                    "shuffle": shuffle, "rule": r1.CLEAN_WIN_RULE, "wall_min": (time.perf_counter() - t0) / 60.0})
        res["decision"] = r1.clean_win([r["summary"] for r in res["arms"]["repertoire"]],
                                       [r["summary"] for r in res["arms"]["repertoire_control"]])
        res_path.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    r1.draw_error_curves(res, out / "rollout_error_curve.png", "Experiment 3, full spidroin repertoire",
                         frame_ms, res["n_test"], (("repertoire", r1.BLUE, "Repertoire model"),
                                                   ("repertoire_control", r1.ORANGE, "Shuffled control")))
    res["comparison_figure"] = r1.draw_comparison(
        ds, splits, (("repertoire", "Repertoire model"), ("repertoire_control", "Shuffled control")),
        inputs, species, frame_ms, out / "web_impact_comparison.png",
        "Experiment 3: every spidroin class sequenced for the species", rollouts, paths.models("exp3"))
    res_path.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    if not args.write_only:
        r1.note(paths.log, "Experiment 3 outcome: " + r1.outcome(res["decision"], "repertoire")
                + f". Wall time {res['wall_min']:.0f} min.")


if __name__ == "__main__":
    main()
