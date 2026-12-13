"""Experiment 2: ground the sequence representation in measured mechanics before it reaches the world model.

    python exp_02_property_prealign.py                # fit the head, train both arms, evaluate
    python exp_02_property_prealign.py --write-only   # redraw figures from saved results and checkpoints
    python exp_02_property_prealign.py --help         # same path flags as experiment 1

Needs experiment 1 to have run: it reuses experiment 1's species, rollouts, split and oracle arm.

Experiment 1 asks the world model to discover a sequence-to-physics map from ~100 (species, dynamics) pairs.
Here that map is learned first, from the whole property table. A ridge head maps the standardised
ESM-2 8M embedding to the four log law parameters. It is fit on every complete row of every species
that is not one of the 15 unseen species, with its strength chosen by species-grouped 5-fold
cross-validation. The world model then receives the head's predicted law parameters, nothing else.

(An earlier head, an 8-dimensional linear bottleneck trained with AdamW, overfit at every weight decay
tried. A 320 -> 8 -> 4 linear map has rank at most 4, so the bottleneck constrained nothing that ridge
does not, and ridge reaches much stronger regularisation.)

Leakage control. Rows of the 15 unseen species are never used to fit or select the head. Training
species receive cross-fitted predictions (each species predicted by a head that never saw it), so
their inputs carry the same kind of prediction error as the unseen species' inputs.

Arms: the grounded sequence model and its shuffled control (the grounded vectors deranged across
training species), three seeds each, with experiment 1's rollouts, split, schedule and decision rule.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import torch

import exp_01_scale_species as r1
import run_experiment as rx
from contract import utc_stamp
from materials import convert_properties

log = logging.getLogger("exp2")

ALPHAS = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
FOLDS = 5


def law_targets(rows) -> np.ndarray:
    """Per row: log E1, log yield strain, log E2, log failure strain (all positive)."""
    out = []
    for r in rows.itertuples():
        law = convert_properties(r.strength, r.strain, r.E, r.toughness).law
        out.append([law.E1, law.yield_strain, max(law.E2, 1e-4), law.failure_strain])
    return np.log(np.asarray(out))


def fit_head(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, dict]:
    """Ridge regression on standardised inputs; returns weights (D, 4) and the standardisation."""
    mx, sx, my = x.mean(0), np.maximum(x.std(0), 1e-3), y.mean(0)
    xs = (x - mx) / sx
    w = np.linalg.solve(xs.T @ xs + alpha * np.eye(xs.shape[1]), xs.T @ (y - my))
    return w, {"mx": mx, "sx": sx, "my": my}


def predict(w: np.ndarray, st: dict, x: np.ndarray) -> np.ndarray:
    return ((x - st["mx"]) / st["sx"]) @ w + st["my"]


def r2(y: np.ndarray, p: np.ndarray) -> list[float]:
    return [float(1 - ((y[:, i] - p[:, i]) ** 2).sum() / ((y[:, i] - y[:, i].mean()) ** 2).sum()) for i in range(y.shape[1])]


def grouped_folds(groups: np.ndarray, k: int, seed: int) -> np.ndarray:
    uniq = np.array(sorted(set(groups.tolist())))
    uniq = uniq[np.random.default_rng(seed).permutation(uniq.size)]
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    return np.array([fold_of[g] for g in groups])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    r1.add_path_args(ap)
    args = ap.parse_args()
    paths = r1.paths_from(args)
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    cur, ds, splits, info, frame_ms = r1.setup(paths)
    species, test_ids = info["species"], info["test_ids"]
    train_ids = sorted(set(ds.silk[splits["train"]].tolist()))
    test_names = {species[s]["species"] for s in test_ids}
    out = paths.out("exp2")
    res_path = out / "results.json"

    table = r1.species_table(paths.masp_table)
    pre = table[~table["species_key"].isin(test_names)].reset_index(drop=True)      # never the unseen species
    held = table[table["species_key"].isin(test_names)].reset_index(drop=True)      # diagnostic only
    emb = r1.esm_embeddings(sorted(set(table["sequence"])), paths.cache / "esm_embeddings.npz")
    x_pre = np.stack([emb[s] for s in pre["sequence"]])
    y_pre = law_targets(pre)
    groups = pre["species_key"].to_numpy()
    folds = grouped_folds(groups, FOLDS, r1.SEED)

    # Ridge strength by species-grouped cross-validation on the pretraining rows only.
    cv = {}
    for a in ALPHAS:
        p = np.zeros_like(y_pre)
        for k in range(FOLDS):
            h, st = fit_head(x_pre[folds != k], y_pre[folds != k], a)
            p[folds == k] = predict(h, st, x_pre[folds == k])
        cv[a] = {"r2": r2(y_pre, p), "mse": float(((p - y_pre) ** 2).mean())}
    alpha = min(cv, key=lambda a: cv[a]["mse"])
    head, st = fit_head(x_pre, y_pre, alpha)
    oof = np.zeros_like(y_pre)
    for k in range(FOLDS):
        h, s2 = fit_head(x_pre[folds != k], y_pre[folds != k], alpha)
        oof[folds == k] = predict(h, s2, x_pre[folds == k])
    held_r2 = r2(law_targets(held), predict(head, st, np.stack([emb[s] for s in held["sequence"]])))

    # Grounded vector per simulated species: mean predicted (log) law parameters over the species' sequences.
    # Training species: out-of-fold predictions (head never saw the species). Unseen species: the full head.
    oof_by_seq: dict[tuple[str, str], list[np.ndarray]] = {}
    for s, sp, v in zip(pre["sequence"], groups, oof):
        oof_by_seq.setdefault((sp, s), []).append(v)
    grounded = {}
    for sid, s in species.items():
        if s["heldout"]:
            grounded[sid] = predict(head, st, np.stack([emb[q] for q in s["sequences"]])).mean(0)
        else:
            grounded[sid] = np.mean([np.mean(oof_by_seq[(s["species"], q)], axis=0) for q in s["sequences"]], axis=0)
    true_log = {sid: np.log([s["E1"], s["yield_strain"], max(s["E2"], 1e-4), s["failure_strain"]])
                for sid, s in species.items()}
    sim_r2_test = r2(np.stack([true_log[s] for s in test_ids]), np.stack([grounded[s] for s in test_ids]))
    sim_r2_train = r2(np.stack([true_log[s] for s in train_ids]), np.stack([grounded[s] for s in train_ids]))

    shuffle = rx.shuffled_assignment(train_ids, r1.SEED)
    inputs = {"grounded": r1.material_rows(ds, grounded, train_ids, {}),
              "grounded_control": r1.material_rows(ds, grounded, train_ids, shuffle)}
    assert np.array_equal(inputs["grounded"][splits["test"]], inputs["grounded_control"][splits["test"]])
    names = ("log E1", "log yield strain", "log E2", "log failure strain")
    fmt = lambda v: ", ".join(f"{n} {x:.2f}" for n, x in zip(names, v))  # noqa: E731

    if not args.write_only:
        r1.note(paths.log,
                f"## Experiment 2: ground the sequence in measured mechanics first ({utc_stamp()})\n\n"
                f"A ridge head (ESM-2 embedding -> the four law parameters, in logs) was fit on {len(pre)} rows from "
                f"{pre['species_key'].nunique()} species, none of them among the 15 unseen species. Ridge strength "
                f"{alpha:g} was chosen by species-grouped 5-fold cross-validation. Cross-validated R² on unseen "
                f"pretraining species: {fmt(cv[alpha]['r2'])}. R² on the {len(held)} rows of the 15 unseen species "
                f"(never used for fitting or selection): {fmt(held_r2)}. Per simulated species (mean over its "
                f"sequences), the grounded vector against the true law parameters: training species (cross-fitted) "
                f"{fmt(sim_r2_train)}; unseen species {fmt(sim_r2_test)}. Rule unchanged: {r1.CLEAN_WIN_RULE}")
        res = r1.run_arms("exp2", ds, splits, inputs, {"grounded": r1.SEEDS, "grounded_control": r1.SEEDS},
                          frame_ms, paths.rollouts("exp1"), paths.models("exp2"), paths.log)
        res.update({"head": {"ridge_alpha": alpha, "cv": {str(k): v for k, v in cv.items()}, "unseen_rows_r2": held_r2,
                             "simulated_species_r2_train": sim_r2_train, "simulated_species_r2_test": sim_r2_test,
                             "rows_pretrain": int(len(pre)), "species_pretrain": int(pre["species_key"].nunique()),
                             "rows_unseen": int(len(held)), "targets": list(names)},
                    "n_test": int(splits["test"].size), "shuffle": shuffle, "rule": r1.CLEAN_WIN_RULE,
                    "wall_min": (time.perf_counter() - t0) / 60.0})
        res["decision"] = r1.clean_win([r["summary"] for r in res["arms"]["grounded"]],
                                       [r["summary"] for r in res["arms"]["grounded_control"]])
        out.mkdir(parents=True, exist_ok=True)
        res_path.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    r1_res = json.loads((paths.out("exp1") / "results.json").read_text(encoding="utf-8"))
    res["arms"]["law_parameters"] = r1_res["arms"]["law_parameters"]   # reference line: same rollouts and split
    r1.draw_error_curves(res, out / "rollout_error_curve.png", "Experiment 2, property-grounded sequence input",
                         frame_ms, res["n_test"], (("grounded", r1.BLUE, "Grounded sequence model"),
                                                   ("grounded_control", r1.ORANGE, "Shuffled control"),
                                                   ("law_parameters", r1.GREEN, "True law parameters, experiment 1")))
    res["comparison_figure"] = r1.draw_comparison(
        ds, splits, (("grounded", "Grounded sequence model"), ("grounded_control", "Shuffled control")),
        inputs, species, frame_ms, out / "web_impact_comparison.png",
        "Experiment 2: sequence -> predicted law parameters -> world model", paths.rollouts("exp1"), paths.models("exp2"))
    del res["arms"]["law_parameters"]
    res_path.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    if not args.write_only:
        r1.note(paths.log, "Experiment 2 outcome: " + r1.outcome(res["decision"], "grounded")
                + f". Wall time {res['wall_min']:.0f} min.")


if __name__ == "__main__":
    main()
