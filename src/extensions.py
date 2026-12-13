"""Stage 4: additive experiments (E1 ablation, E2 seeds, E3 leave-one-material-out, E4
sequence regressor; E5 temporal stride, E6 complete leave-one-material-out, E8
representation geometry, E9 tabular baseline from initial conditions). Strictly additive: everything is written under
results/extensions/; stage 1-3 artefacts are only read. (E7, the shot-4 overlay fix, is in
render.py.)

    python src/extensions.py E1 | E2 | E3 | E4 | E5 | E6 | E8 | E9

Every retrain uses the stage-2 TrainConfig unchanged except for the field the experiment
varies, and is evaluated with the stage-2 evaluation code on the splits it records.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from contract import RAW_TABLE, RESULTS_DIR, ROOT, SEED, WEB_JSON, append_run_log, utc_stamp
from materials import PROPERTY_COLUMNS, load_silks

log = logging.getLogger("extensions")

EXT_DIR: Path = RESULTS_DIR / "extensions"
CKPT_DIR: Path = EXT_DIR / "checkpoints"
BOX_MIN = {"E1": 30.0, "E2": 45.0, "E3": 75.0, "E4": 60.0}
E1_CLEARLY_WORSE = 0.10    # pre-stated: ablated held-out MAE >= 10% above conditioned


def _stage2_metrics() -> dict:
    return json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))


def _train_eval(name: str, keep_curves: bool = False, **overrides) -> dict:
    """Train with the stage-2 config plus overrides; evaluate on its own splits."""
    from evaluate import evaluate_checkpoint
    from train import TrainConfig, train

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = replace(TrainConfig(), out_path=CKPT_DIR / f"{name}.pt", log_gates=False, **overrides)
    t0 = time.perf_counter()
    res = train(cfg)
    ev = evaluate_checkpoint(cfg.out_path)
    iters = {}
    for h in res.history:
        iters[h["phase"]] = max(iters.get(h["phase"], 0), h["iter"])
    ev.update({"name": name, "overrides": {k: (list(v) if isinstance(v, tuple) else v) for k, v in overrides.items()},
               "gate1": res.gate1, "train_wall_s": res.wall_s, "total_wall_s": time.perf_counter() - t0,
               "iters_per_phase_logged": iters, "final": res.final})
    if not keep_curves:
        for split in ("val", "test"):
            ev[split].pop("rmse_curve", None)
    return ev


def _summ(ev: dict, split: str) -> dict:
    s = ev[split]
    return {"mae": s["ttf"]["mae"], "baseline_mae": s["ttf"]["baseline_mae"], "n_ruptured": s["ttf"]["n_ruptured"],
            "n_rollouts": s["rollouts"], "signed_mean_error": s["ttf"]["signed_mean_error"],
            "auc": s["auc_survive_fail"], "rmse_at": s.get("rmse_at")}


def _write(name: str, payload: dict) -> Path:
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    path = EXT_DIR / name
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8", newline="\n")
    return path


def _f(x: float | None, spec: str = ".2f") -> str:
    return "n/a" if x is None else format(x, spec)


# ----------------------------------------------------------------------- E1


def e1() -> None:
    t0 = time.perf_counter()
    m = _stage2_metrics()
    append_run_log(f"- {utc_stamp()} E1 start (material-conditioning ablation, box {BOX_MIN['E1']:.0f} min). "
                   f"Pre-stated rule: 'clearly worse' = ablated held-out MAE at least {E1_CLEARLY_WORSE:.0%} above "
                   "the conditioned model's; otherwise conditioning is judged to have no effect.")
    ev = _train_eval("e1_zero_material", zero_material=True)
    cond = {"val": {"mae": m["val"]["ttf"]["mae"], "n_ruptured": m["val"]["ttf"]["n_ruptured"],
                    "baseline_mae": m["val"]["ttf"]["baseline_mae"], "auc": m["val"]["auc_survive_fail"]},
            "test": {"mae": m["test"]["ttf"]["mae"], "n_ruptured": m["test"]["ttf"]["n_ruptured"],
                     "baseline_mae": m["test"]["ttf"]["baseline_mae"], "auc": m["test"]["auc_survive_fail"]}}
    abl = {"val": _summ(ev, "val"), "test": _summ(ev, "test")}
    rel = {s: (abl[s]["mae"] - cond[s]["mae"]) / cond[s]["mae"] for s in ("val", "test")}
    worse = rel["test"] >= E1_CLEARLY_WORSE
    verdict = ("held-out MAE clearly worse without material conditioning: the model uses material properties"
               if worse else "FINDING: conditioning has no effect")
    out = {"conditioned": cond, "ablated": abl, "relative_change_mae": rel, "clearly_worse_threshold": E1_CLEARLY_WORSE,
           "verdict": verdict, "note": "same architecture and parameter count; material latent replaced by zeros; "
           "same splits (seed 0), same time-capped schedule", "ablated_run": ev,
           "wall_s": time.perf_counter() - t0}
    _write("e1_ablation.json", out)
    append_run_log(
        f"- {utc_stamp()} **E1 (conditioning ablation)** — held-out MAE conditioned {_f(cond['test']['mae'])} vs "
        f"ablated {_f(abl['test']['mae'])} (relative change {rel['test']:+.3f}; n = {abl['test']['n_ruptured']} ruptured "
        f"held-out rollouts), held-out AUC {_f(cond['test']['auc'], '.3f')} vs {_f(abl['test']['auc'], '.3f')}; "
        f"validation MAE {_f(cond['val']['mae'])} vs {_f(abl['val']['mae'])} (relative change {rel['val']:+.3f}; "
        f"n = {abl['val']['n_ruptured']}), AUC {_f(cond['val']['auc'], '.3f')} vs {_f(abl['val']['auc'], '.3f')}; "
        f"wall {out['wall_s'] / 60:.1f} min — **{'CONDITIONING USED' if worse else 'FINDING: conditioning has no effect'}**")


# ----------------------------------------------------------------------- E2


def e2() -> None:
    from evaluate import measure_speedup
    from train import load_checkpoint, load_dataset

    t0 = time.perf_counter()
    box = 60.0 * BOX_MIN["E2"]
    m = _stage2_metrics()
    runs = [{"seed": SEED, "source": "stage 2", "val_mae": m["val"]["ttf"]["mae"], "test_mae": m["test"]["ttf"]["mae"],
             "val_auc": m["val"]["auc_survive_fail"], "test_auc": m["test"]["auc_survive_fail"],
             "rmse_at": m["val"]["rmse_at"], "speedup": m["speedup"]["speedup"],
             "n_val_ruptured": m["val"]["ttf"]["n_ruptured"], "n_test_ruptured": m["test"]["ttf"]["n_ruptured"]}]
    skipped = []
    est = None
    ds = load_dataset()
    for seed in (1, 2, 3, 4):
        if est is not None and (time.perf_counter() - t0) + est > box:
            skipped.append(seed)
            continue
        s0 = time.perf_counter()
        ev = _train_eval(f"e2_seed{seed}", seed=seed)
        model, norm, ck = load_checkpoint(CKPT_DIR / f"e2_seed{seed}.pt")
        sp = measure_speedup(model, norm, ds, int(ck["splits"]["test"][0]))
        runs.append({"seed": seed, "source": "E2", "val_mae": ev["val"]["ttf"]["mae"], "test_mae": ev["test"]["ttf"]["mae"],
                     "val_auc": ev["val"]["auc_survive_fail"], "test_auc": ev["test"]["auc_survive_fail"],
                     "rmse_at": ev["val"]["rmse_at"], "speedup": sp["speedup"],
                     "n_val_ruptured": ev["val"]["ttf"]["n_ruptured"], "n_test_ruptured": ev["test"]["ttf"]["n_ruptured"],
                     "test_baseline_mae": ev["test"]["ttf"]["baseline_mae"], "val_baseline_mae": ev["val"]["ttf"]["baseline_mae"]})
        est = time.perf_counter() - s0
        append_run_log(f"- {utc_stamp()} E2 seed {seed}: val MAE {_f(runs[-1]['val_mae'])} (n={runs[-1]['n_val_ruptured']}), "
                       f"held-out MAE {_f(runs[-1]['test_mae'])} (n={runs[-1]['n_test_ruptured']}), held-out AUC "
                       f"{_f(runs[-1]['test_auc'], '.3f')}, {est / 60:.1f} min")

    def ms(key: str) -> dict:
        vals = np.array([r[key] for r in runs if r[key] is not None], dtype=float)
        return {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if vals.size > 1 else None, "n_runs": int(vals.size)}

    stats = {k: ms(k) for k in ("val_mae", "test_mae", "val_auc", "test_auc", "speedup")}
    stats["rmse_at"] = {h: {"mean": float(np.mean([r["rmse_at"][h] for r in runs])),
                            "std": float(np.std([r["rmse_at"][h] for r in runs], ddof=1)) if len(runs) > 1 else None}
                        for h in runs[0]["rmse_at"]}
    gap = m["test"]["ttf"]["baseline_mae"] - stats["test_mae"]["mean"]
    within_noise = stats["test_mae"]["std"] is not None and abs(gap) <= 2 * stats["test_mae"]["std"]
    out = {"runs": runs, "stats": stats, "seeds_skipped_for_time": skipped,
           "heldout_baseline_mae": m["test"]["ttf"]["baseline_mae"], "gap_baseline_minus_mean_heldout_mae": gap,
           "gap_within_two_std": within_noise, "split_seed_fixed": SEED, "wall_s": time.perf_counter() - t0,
           "note": "baseline MAE does not depend on the model seed (fixed split), so the gap compares one fixed "
                   "number with the seed mean"}
    _write("e2_seeds.json", out)
    s = stats
    append_run_log(
        f"- {utc_stamp()} **E2 (seed replication)** — {len(runs)} runs (seeds {[r['seed'] for r in runs]}; skipped "
        f"for time: {skipped or 'none'}): held-out MAE {s['test_mae']['mean']:.2f} ± {_f(s['test_mae']['std'])} "
        f"(baseline {m['test']['ttf']['baseline_mae']:.2f}, n = {m['test']['ttf']['n_ruptured']} ruptured held-out "
        f"rollouts per run), held-out AUC {s['test_auc']['mean']:.3f} ± {_f(s['test_auc']['std'], '.3f')}; val MAE "
        f"{s['val_mae']['mean']:.2f} ± {_f(s['val_mae']['std'])}, val AUC {s['val_auc']['mean']:.3f} ± "
        f"{_f(s['val_auc']['std'], '.3f')}; RMSE@10 {s['rmse_at']['10']['mean']:.4f} ± {_f(s['rmse_at']['10']['std'], '.4f')}; "
        f"speedup {s['speedup']['mean']:.0f} ± {_f(s['speedup']['std'], '.0f')}x; gap to baseline "
        f"{gap:+.2f} frames {'within' if within_noise else 'outside'} 2 std — **RECORDED**")


# ----------------------------------------------------------------------- E3


def e3() -> None:
    t0 = time.perf_counter()
    box = 60.0 * BOX_MIN["E3"]
    silks = load_silks()
    order = [e["id"] for e in silks]   # fixed order: silk00 .. silk11
    folds, skipped = [], []
    est = None
    for sid in order:
        if est is not None and (time.perf_counter() - t0) + est > box:
            skipped.append(sid)
            continue
        s0 = time.perf_counter()
        ev = _train_eval(f"e3_loo_{sid}", heldout_ids=(sid,))
        entry = next(e for e in silks if e["id"] == sid)
        folds.append({"heldout": sid, "species": entry["species"], **_summ(ev, "test"),
                      "toughness_fit_rel_error": entry["conversion"]["toughness_rel_error"],
                      "val": _summ(ev, "val"), "wall_s": time.perf_counter() - s0})
        est = time.perf_counter() - s0
        f = folds[-1]
        append_run_log(f"- {utc_stamp()} E3 fold {sid}: held-out MAE {_f(f['mae'])} vs baseline {_f(f['baseline_mae'])} "
                       f"(n = {f['n_ruptured']} ruptured of {f['n_rollouts']}), AUC {_f(f['auc'], '.3f')}, {est / 60:.1f} min")
    scored = [f for f in folds if f["mae"] is not None]
    maes = np.array([f["mae"] for f in scored])
    bases = np.array([f["baseline_mae"] for f in scored])
    tough = np.array([f["toughness_fit_rel_error"] for f in scored])

    def rank(a: np.ndarray) -> np.ndarray:
        return np.argsort(np.argsort(a)).astype(float)

    corr = {"n_folds": int(maes.size)}
    if maes.size >= 3:
        corr["pearson"] = float(np.corrcoef(maes, tough)[0, 1])
        corr["spearman"] = float(np.corrcoef(rank(maes), rank(tough))[0, 1])
    else:
        corr["pearson"] = corr["spearman"] = None
    aucs = [f["auc"] for f in folds if f["auc"] is not None]
    dist = {
        "folds_run": len(folds), "folds_skipped_for_time": skipped, "folds_with_ruptures": int(maes.size),
        "mae_median": float(np.median(maes)) if maes.size else None,
        "mae_range": [float(maes.min()), float(maes.max())] if maes.size else None,
        "mae_mean": float(maes.mean()) if maes.size else None,
        "baseline_median": float(np.median(bases)) if bases.size else None,
        "folds_beating_baseline": int(np.sum(maes < bases)),
        "auc_median": float(np.median(aucs)) if aucs else None,
        "auc_range": [float(min(aucs)), float(max(aucs))] if aucs else None,
        "auc_folds_defined": len(aucs),
        "corr_heldout_mae_vs_toughness_fit_error": corr,
        "complete": len(folds) == len(order),
    }
    out = {"folds": folds, "distribution": dist, "wall_s": time.perf_counter() - t0,
           "note": "one seed (0) per fold; validation = 20% of the 11 training silks' rollouts; fixed fold order silk00..silk11"}
    _write("e3_loo.json", out)
    append_run_log(
        f"- {utc_stamp()} **E3 (leave-one-material-out)** — {len(folds)}/{len(order)} folds run (skipped for time: "
        f"{skipped or 'none'}): held-out MAE median {_f(dist['mae_median'])}, range {dist['mae_range']}, vs baseline "
        f"median {_f(dist['baseline_median'])}; {dist['folds_beating_baseline']}/{maes.size} folds beat their baseline; "
        f"AUC median {_f(dist['auc_median'], '.3f')} range {dist['auc_range']} ({len(aucs)} folds defined); n ruptured "
        f"per fold {[f['n_ruptured'] for f in folds]}; correlation of fold MAE with toughness fit error: Pearson "
        f"{_f(corr['pearson'], '.3f')}, Spearman {_f(corr['spearman'], '.3f')} over {corr['n_folds']} folds — "
        f"**{'COMPLETE' if dist['complete'] else 'PARTIAL'}**")


# ----------------------------------------------------------------------- E4


AA = "ACDEFGHIKLMNPQRSTVWY"


def sequence_features(seq: str) -> np.ndarray:
    """Composition and repeat-architecture features; no language model."""
    seq = str(seq).upper()
    n = max(len(seq), 1)
    comp = [seq.count(a) / n for a in AA]
    runs = [len(r) for r in re.findall(r"A{4,}", seq)]
    runs_arr = np.array(runs) if runs else np.zeros(1)
    spacers = [len(s) for s in re.split(r"A{4,}", seq)[1:-1]] or [0]
    motifs = [len(re.findall(f"(?=GG{x})", seq)) / n for x in "AQYLRS"]
    feats = [np.log(n), len(runs) / n * 100, runs_arr.mean(), runs_arr.max(),
             sum(1 for r in runs if 4 <= r <= 5) / n * 100, sum(1 for r in runs if 6 <= r <= 7) / n * 100,
             sum(1 for r in runs if r >= 8) / n * 100, np.mean(spacers), np.std(spacers),
             len(re.findall("(?=GPG)", seq)) / n, len(re.findall("(?=QQ)", seq)) / n,
             len(re.findall("(?=GGX)".replace("X", "[A-Z]"), seq)) / n, *motifs]
    return np.array(comp + feats, dtype=float)


def _ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    xb = np.hstack([x, np.ones((x.shape[0], 1))])
    reg = alpha * np.eye(xb.shape[1])
    reg[-1, -1] = 0.0
    return np.linalg.solve(xb.T @ xb + reg, xb.T @ y)


def _predict(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.hstack([x, np.ones((x.shape[0], 1))]) @ w


def e4() -> None:
    import pandas as pd

    t0 = time.perf_counter()
    df = pd.read_csv(RAW_TABLE).dropna(subset=["sequence", *PROPERTY_COLUMNS]).reset_index(drop=True)
    df["species_key"] = df["genus"].astype(str) + " " + df["species"].astype(str)
    x = np.stack([sequence_features(s) for s in df["sequence"]])
    y = df[list(PROPERTY_COLUMNS)].to_numpy(float)
    rng = np.random.default_rng(SEED)
    species = np.array(sorted(df["species_key"].unique()))
    species = species[rng.permutation(species.size)]
    n_test = int(round(0.2 * species.size))
    test_sp = set(species[:n_test].tolist())
    is_test = df["species_key"].isin(test_sp).to_numpy()
    xtr, ytr, xte, yte = x[~is_test], y[~is_test], x[is_test], y[is_test]
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-9
    ymu, ysd = ytr.mean(0), ytr.std(0)
    xtr_n, xte_n = (xtr - mu) / sd, (xte - mu) / sd
    # alpha by 5-fold species-grouped CV on the training species only
    tr_species = df.loc[~is_test, "species_key"].to_numpy()
    uniq = np.array(sorted(set(tr_species)))
    uniq = uniq[np.random.default_rng(SEED + 1).permutation(uniq.size)]
    fold_of = {s: i % 5 for i, s in enumerate(uniq)}
    folds = np.array([fold_of[s] for s in tr_species])
    alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
    cv = {}
    for a in alphas:
        err = 0.0
        for k in range(5):
            tr, va = folds != k, folds == k
            w = _ridge(xtr_n[tr], (ytr[tr] - ymu) / ysd, a)
            err += float(np.sum((_predict(xtr_n[va], w) - (ytr[va] - ymu) / ysd) ** 2))
        cv[a] = err
    alpha = min(cv, key=cv.get)
    w = _ridge(xtr_n, (ytr - ymu) / ysd, alpha)
    pred = _predict(xte_n, w) * ysd + ymu
    r2 = {c: float(1 - np.sum((yte[:, i] - pred[:, i]) ** 2) / np.sum((yte[:, i] - yte[:, i].mean()) ** 2))
          for i, c in enumerate(PROPERTY_COLUMNS)}
    out = {"r2_species_heldout": r2, "r2_mean": float(np.mean(list(r2.values()))), "alpha": alpha, "cv_sse": cv,
           "rows_train": int((~is_test).sum()), "rows_test": int(is_test.sum()),
           "species_train": int(species.size - n_test), "species_test": n_test, "n_features": int(x.shape[1]),
           "model": "ridge regression on standardised composition + poly-Ala / GGX / repeat-spacer features",
           "comparison_caveat": "Lu, Kaplan & Buehler 2023 (10.1002/adfm.202311324) report an average R-squared near "
           "0.75 for forward prediction and Pandey, Chen & Keten 2024 (10.1038/s43246-024-00519-y) report their own "
           "figures; their splits and feature sets differ from this species-held-out ridge baseline, so any "
           "comparison is indicative only, not like-for-like.",
           "note": "rows sharing a measured tuple are not deduplicated; the species split keeps them on one side",
           "wall_s": time.perf_counter() - t0}
    _write("e4_regressor.json", out)
    append_run_log(
        f"- {utc_stamp()} **E4 (sequence regressor)** — species-held-out R² ({n_test} test species, "
        f"{out['rows_test']} rows): " + ", ".join(f"{k} {v:.3f}" for k, v in r2.items())
        + f"; mean {out['r2_mean']:.3f}; ridge alpha {alpha:g} by grouped CV on training species; "
        "indicative comparison only (splits and features differ from the published work) — **RECORDED**")


# ----------------------------------------------------------------------- E5

E5_STRIDES: tuple[int, ...] = (1, 5, 10)
E5_WIDTHS: tuple[int, ...] = (96, 192)
# Pre-stated criteria, fixed before any E5 number exists (logged at E5 start).
E5_PRIMARY_PASS = 1.0          # final single-step val latent loss / copy-previous-latent loss
E5_PRIMARY_CLEAR = 0.7
E5_SECONDARY_REL = 0.20        # val TTF MAE at least 20% below the mean baseline
E5_FOURTH_FACTOR = 0.8         # "clearly beats": model RMSE <= 0.8 x each persistence baseline ...
E5_FOURTH_FRAMES = (10, 20, 50, 100)   # ... at every one of these frames from contact (validation)


def _frame_dt_ms() -> float:
    cal = json.loads((ROOT / "data" / "calibration.json").read_text(encoding="utf-8"))
    return 1000.0 * float(cal["sim"]["frame_dt"])


def param_counts(model) -> dict[str, int]:
    """Trainable parameters per top-level module (heads listed separately) and total."""
    out = {}
    for name, mod in model.named_children():
        if name == "heads":
            for h, hm in mod.items():
                out[f"heads.{h}"] = sum(p.numel() for p in hm.parameters())
        else:
            out[name] = sum(p.numel() for p in mod.parameters())
    out["total"] = sum(p.numel() for p in model.parameters())
    return out


def _model_for_counts(latent: int, stride: int):
    from model import TTF_CLIP, ModelConfig, WorldModel
    web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    n, e = web["n_nodes"], web["n_edges"]
    return WorldModel(ModelConfig(state_dim=6 * n + e, n_nodes=n, n_edges=e, latent=latent,
                                  ttf_clip=TTF_CLIP / stride))


def persistence_curves(ds, rows: np.ndarray, stride: int, radius: float) -> dict[str, list[float]]:
    """Position-RMSE baselines per open-loop step at the given stride (step j = frame j*stride):
    hold = frame 0 held fixed; copy_prev = the true previous strided frame (teacher-forced)."""
    from evaluate import rmse_by_horizon, strided_frames
    fr = strided_frames(stride)
    n3 = 3 * ds.n_nodes
    true = np.asarray(ds.features[rows][:, fr, :n3], dtype=np.float64).reshape(rows.size, fr.size, ds.n_nodes, 3)
    hold = np.repeat(true[:, :1], fr.size, axis=1)
    prev = np.concatenate([true[:, :1], true[:, :-1]], axis=1)
    return {"hold_frame0": rmse_by_horizon(hold, true, radius).tolist(),
            "copy_previous": rmse_by_horizon(prev, true, radius).tolist()}


def _e5_run(name: str, stride: int, latent: int, dt_ms: float) -> dict:
    from train import load_dataset
    ev = _train_eval(name, keep_curves=True, stride=stride, latent=latent)
    ds = load_dataset()
    web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    import torch
    ck = torch.load(CKPT_DIR / f"{name}.pt", weights_only=False)
    splits = {k: np.asarray(v, dtype=np.int64) for k, v in ck["splits"].items()}
    run = {"name": name, "stride": stride, "latent": latent, "ms_per_step": stride * dt_ms,
           "latent_loss": {"final_transition": ev["final"]["val_latent"],
                           "final_copy_previous_latent": ev["final"]["val_latent_persistence"],
                           "final_ratio": ev["final"]["ratio_to_persistence"],
                           "after_phase1_transition": ev["gate1"]["val_latent_end"],
                           "after_phase1_copy_previous_latent": ev["gate1"]["val_latent_persistence"],
                           "after_phase1_ratio": ev["gate1"]["val_latent_end"] / ev["gate1"]["val_latent_persistence"],
                           "windows": "1024 single-step validation windows, frames (t, t + stride)"},
           "gate1": ev["gate1"], "train_wall_s": ev["train_wall_s"], "iters_per_phase_logged": ev["iters_per_phase_logged"]}
    for split in ("val", "test"):
        t = ev[split]["ttf"]
        run[split] = {
            "rollouts": ev[split]["rollouts"], "n_ruptured": t["n_ruptured"],
            "mae_frames": t["mae"], "baseline_mae_frames": t["baseline_mae"],
            "mae_steps": t["mae"] / stride, "baseline_mae_steps": t["baseline_mae"] / stride,
            "mae_ms": t["mae"] * dt_ms, "baseline_mae_ms": t["baseline_mae"] * dt_ms,
            "signed_mean_error_ms": t["signed_mean_error"] * dt_ms,
            "relative_improvement": t["relative_improvement"], "auc": ev[split]["auc_survive_fail"],
            "rmse_curve": {"frames": list(range(0, 120, stride)), "model": ev[split]["rmse_curve"],
                           **persistence_curves(ds, splits[split], stride, web["web_radius"])},
        }
    v = run["val"]
    ratio = run["latent_loss"]["final_ratio"]
    fourth = {}
    for f in E5_FOURTH_FRAMES:
        j = f // stride
        model_r, hold_r, prev_r = v["rmse_curve"]["model"][j], v["rmse_curve"]["hold_frame0"][j], v["rmse_curve"]["copy_previous"][j]
        fourth[str(f)] = {"model": model_r, "hold_frame0": hold_r, "copy_previous": prev_r,
                          "met": model_r <= E5_FOURTH_FACTOR * min(hold_r, prev_r)}
    run["criteria"] = {
        "primary": ratio < E5_PRIMARY_PASS, "primary_clear": ratio < E5_PRIMARY_CLEAR, "primary_ratio": ratio,
        "secondary": v["relative_improvement"] is not None and v["relative_improvement"] >= E5_SECONDARY_REL,
        "tertiary": run["test"]["mae_frames"] is not None and run["test"]["mae_frames"] < run["test"]["baseline_mae_frames"],
        "fourth": all(x["met"] for x in fourth.values()), "fourth_detail": fourth,
    }
    return run


def _e5_line(r: dict) -> str:
    c, v, t = r["criteria"], r["val"], r["test"]
    met = [n for n in ("primary", "secondary", "tertiary", "fourth") if c[n]]
    return (f"| {r['stride']} | {r['latent']} | {r['ms_per_step']:.1f} | {r['latent_loss']['final_transition']:.4f} | "
            f"{r['latent_loss']['final_copy_previous_latent']:.4f} | {c['primary_ratio']:.3f} | "
            f"{v['mae_steps']:.2f} st / {v['mae_ms']:.2f} ms vs {v['baseline_mae_steps']:.2f} st / {v['baseline_mae_ms']:.2f} ms (n={v['n_ruptured']}) | "
            f"{t['mae_steps']:.2f} st / {t['mae_ms']:.2f} ms vs {t['baseline_mae_steps']:.2f} st / {t['baseline_mae_ms']:.2f} ms (n={t['n_ruptured']}) | "
            f"{_f(v['auc'], '.3f')} / {_f(t['auc'], '.3f')} | "
            + " / ".join(f"{c['fourth_detail'][str(f)]['model']:.4f} ({c['fourth_detail'][str(f)]['hold_frame0']:.4f}, "
                         f"{c['fourth_detail'][str(f)]['copy_previous']:.4f})" for f in E5_FOURTH_FRAMES)
            + f" | {', '.join(met) or 'none'}{' (primary clear)' if c['primary_clear'] else ''} |")


def e5() -> None:
    t0 = time.perf_counter()
    dt_ms = _frame_dt_ms()
    append_run_log(
        f"- {utc_stamp()} E5 start (temporal stride k in {list(E5_STRIDES)}, stage-2 config, seed {SEED}, same splits "
        f"and silks; countdown target in strided steps, clip 60/k; event horizon stays 60 frames). Pre-stated criteria, "
        f"fixed before any E5 number: primary = final single-step val latent loss / copy-previous-latent loss on the same "
        f"strided windows < {E5_PRIMARY_PASS} (clear pass < {E5_PRIMARY_CLEAR}); secondary = val TTF MAE at least "
        f"{E5_SECONDARY_REL:.0%} below the mean baseline; tertiary = held-out TTF MAE below its baseline; fourth = val "
        f"open-loop position RMSE <= {E5_FOURTH_FACTOR} x each of hold-frame-0 and copy-previous-frame at every one of "
        f"frames {list(E5_FOURTH_FRAMES)} from contact. Best k = lowest primary ratio among k meeting the primary; width "
        f"sweep {list(E5_WIDTHS)} only at that k. Best E5 checkpoint (for E8) = lowest primary ratio over all E5 runs. "
        f"Frame interval {dt_ms:.2f} ms. Nothing else tuned.")
    counts = {str(w): param_counts(_model_for_counts(w, 1)) for w in E5_WIDTHS}
    append_run_log(f"- {utc_stamp()} E5 parameter counts (latent 96, as stage 2): "
                   + ", ".join(f"{k} {v:,}" for k, v in counts["96"].items()))
    runs = []
    for k in E5_STRIDES:
        r = _e5_run(f"e5_k{k}_w96", k, 96, dt_ms)
        runs.append(r)
        _write("e5_stride.json", {"criteria_prestated": True, "runs": runs, "param_counts": counts, "partial": True})
        append_run_log(f"- {utc_stamp()} E5 k={k}: ratio {r['criteria']['primary_ratio']:.3f}, val MAE "
                       f"{r['val']['mae_ms']:.2f} ms vs {r['val']['baseline_mae_ms']:.2f} ms (n={r['val']['n_ruptured']}), "
                       f"held-out MAE {r['test']['mae_ms']:.2f} ms vs {r['test']['baseline_mae_ms']:.2f} ms "
                       f"(n={r['test']['n_ruptured']}), AUC val {_f(r['val']['auc'], '.3f')} held-out {_f(r['test']['auc'], '.3f')}, "
                       f"{r['train_wall_s'] / 60:.1f} min")
    passing = [r for r in runs if r["criteria"]["primary"]]
    sweep: dict = {}
    if passing:
        best = min(passing, key=lambda r: r["criteria"]["primary_ratio"])
        append_run_log(f"- {utc_stamp()} E5 width sweep at k={best['stride']} (best primary ratio "
                       f"{best['criteria']['primary_ratio']:.3f}); latent 192 parameter counts: "
                       + ", ".join(f"{k} {v:,}" for k, v in param_counts(_model_for_counts(192, best["stride"])).items()))
        for w in E5_WIDTHS:
            if w == best["latent"]:
                continue
            runs.append(_e5_run(f"e5_k{best['stride']}_w{w}", best["stride"], w, dt_ms))
        sweep = {"ran": True, "stride": best["stride"], "widths": list(E5_WIDTHS)}
    else:
        sweep = {"ran": False, "reason": "no stride beat copy-previous-latent persistence (primary ratio >= 1.0 at every k)"}
    best_ck = min(runs, key=lambda r: r["criteria"]["primary_ratio"])
    out = {"criteria_prestated": {"primary_pass": E5_PRIMARY_PASS, "primary_clear": E5_PRIMARY_CLEAR,
                                  "secondary_rel": E5_SECONDARY_REL, "fourth_factor": E5_FOURTH_FACTOR,
                                  "fourth_frames": list(E5_FOURTH_FRAMES)},
           "frame_dt_ms": dt_ms, "param_counts": counts, "runs": runs, "width_sweep": sweep,
           "best_checkpoint": {"name": best_ck["name"], "rule": "lowest primary ratio over all E5 runs"},
           "note": "MAE is over ruptured rollouts only (n given); steps = strided model steps, ms = steps x stride x frame interval; "
                   "copy_previous position baseline is teacher-forced (uses the true previous strided frame)",
           "wall_s": time.perf_counter() - t0, "partial": False}
    _write("e5_stride.json", out)
    header = ("| k | latent | ms/step | transition loss | copy-prev-latent loss | ratio | val TTF MAE vs baseline | "
              "held-out TTF MAE vs baseline | AUC val / held-out | val RMSE at frames "
              + ", ".join(str(f) for f in E5_FOURTH_FRAMES) + " (hold-0, copy-prev) | criteria met |")
    append_run_log("\n" + header + "\n|" + " --- |" * 11 + "\n" + "\n".join(_e5_line(r) for r in runs) + "\n")
    met_k = [r["stride"] for r in passing]
    append_run_log(
        f"- {utc_stamp()} **E5 (temporal stride)** — primary met at k = {met_k or 'none'}; width sweep "
        f"{'ran at k=' + str(sweep['stride']) if sweep['ran'] else 'skipped: ' + sweep['reason']}; best checkpoint "
        f"{best_ck['name']} (ratio {best_ck['criteria']['primary_ratio']:.3f}); wall {out['wall_s'] / 60:.1f} min — "
        f"**{'PRIMARY MET' if passing else 'PRIMARY NOT MET'}**")


# ----------------------------------------------------------------------- E6


def _rank(a: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(a)).astype(float)


def _corr(x: np.ndarray, y: np.ndarray) -> dict:
    if x.size < 3:
        return {"n": int(x.size), "pearson": None, "spearman": None}
    return {"n": int(x.size), "pearson": float(np.corrcoef(x, y)[0, 1]),
            "spearman": float(np.corrcoef(_rank(x), _rank(y))[0, 1])}


def e6() -> None:
    """Complete E3: run the folds it skipped for time, then rewrite e3_loo.json with all folds."""
    t0 = time.perf_counter()
    path = EXT_DIR / "e3_loo.json"
    prev = json.loads(path.read_text(encoding="utf-8"))
    silks = load_silks()
    order = [e["id"] for e in silks]
    done = {f["heldout"] for f in prev["folds"]}
    todo = [sid for sid in order if sid not in done]
    append_run_log(f"- {utc_stamp()} E6 start (complete leave-one-material-out): running the {len(todo)} folds E3 skipped "
                   f"for time, {todo}, with the E3 config (stage-2 TrainConfig, seed {SEED}, one seed per fold); then "
                   f"e3_loo.json is rewritten with all {len(order)} folds.")
    new = []
    for sid in todo:
        s0 = time.perf_counter()
        ev = _train_eval(f"e3_loo_{sid}", heldout_ids=(sid,))
        entry = next(e for e in silks if e["id"] == sid)
        new.append({"heldout": sid, "species": entry["species"], **_summ(ev, "test"),
                    "toughness_fit_rel_error": entry["conversion"]["toughness_rel_error"],
                    "val": _summ(ev, "val"), "wall_s": time.perf_counter() - s0, "run_by": "E6"})
        f = new[-1]
        append_run_log(f"- {utc_stamp()} E6 fold {sid}: held-out MAE {_f(f['mae'])} vs baseline {_f(f['baseline_mae'])} "
                       f"(n = {f['n_ruptured']} ruptured of {f['n_rollouts']}), AUC {_f(f['auc'], '.3f')}, "
                       f"{f['wall_s'] / 60:.1f} min")
    by_id = {f["heldout"]: {**f, "run_by": f.get("run_by", "E3")} for f in prev["folds"] + new}
    folds = [by_id[sid] for sid in order if sid in by_id]
    scored = [f for f in folds if f["mae"] is not None]
    maes = np.array([f["mae"] for f in scored])
    bases = np.array([f["baseline_mae"] for f in scored])
    tough = np.array([f["toughness_fit_rel_error"] for f in scored])
    ex = np.array([f["heldout"] != "silk03" for f in scored])
    aucs = [f["auc"] for f in folds if f["auc"] is not None]
    dist = {
        "folds_run": len(folds), "folds_with_ruptures": int(maes.size),
        "mae_median": float(np.median(maes)), "mae_range": [float(maes.min()), float(maes.max())],
        "mae_mean": float(maes.mean()), "baseline_median": float(np.median(bases)),
        "folds_beating_baseline": int(np.sum(maes < bases)),
        "auc_median": float(np.median(aucs)) if aucs else None,
        "auc_range": [float(min(aucs)), float(max(aucs))] if aucs else None, "auc_folds_defined": len(aucs),
        "corr_heldout_mae_vs_toughness_fit_error": _corr(maes, tough),
        "corr_heldout_mae_vs_toughness_fit_error_excluding_silk03": _corr(maes[ex], tough[ex]),
        "complete": len(folds) == len(order),
    }
    out = {"folds": folds, "distribution": dist, "wall_s": prev.get("wall_s", 0.0) + time.perf_counter() - t0,
           "note": "one seed (0) per fold; validation = 20% of the 11 training silks' rollouts; folds silk00-silk06 run "
                   "by E3, the rest by E6 with the same config (the stride-1 code path is unchanged; verified to "
                   "reproduce stage-2 metrics exactly)", "previous_partial": prev["distribution"]}
    _write("e3_loo.json", out)
    c, cx = dist["corr_heldout_mae_vs_toughness_fit_error"], dist["corr_heldout_mae_vs_toughness_fit_error_excluding_silk03"]
    append_run_log(
        f"- {utc_stamp()} **E6 (leave-one-material-out, complete)** — {len(folds)}/{len(order)} folds: held-out MAE median "
        f"{dist['mae_median']:.2f}, range {dist['mae_range'][0]:.2f}–{dist['mae_range'][1]:.2f}, vs baseline median "
        f"{dist['baseline_median']:.2f}; {dist['folds_beating_baseline']}/{maes.size} folds beat their baseline; AUC median "
        f"{_f(dist['auc_median'], '.3f')} over {len(aucs)} folds where defined; n ruptured per fold "
        f"{[f['n_ruptured'] for f in folds]}; fold MAE vs toughness fit error: Pearson {_f(c['pearson'], '.3f')}, Spearman "
        f"{_f(c['spearman'], '.3f')} (n={c['n']}); excluding silk03: Pearson {_f(cx['pearson'], '.3f')}, Spearman "
        f"{_f(cx['spearman'], '.3f')} (n={cx['n']}) — **{'COMPLETE' if dist['complete'] else 'PARTIAL'}**")


# ----------------------------------------------------------------------- E8

# Pre-stated definitions (logged at E8 start, before any number is computed).
E8_COLLAPSE_FRAC = 0.5     # collapse: open-loop effective rank first falls below 50% of its frame-0 value
E8_TAKEOFF_RMSE = 0.05     # RMSE takeoff: first frame where val open-loop RMSE / web radius exceeds 5% (gate 3)
E8_TRACK_R = 0.7           # "tracks": |r| >= 0.7 and permutation p < 0.05 (12 silks)
E8_TRACK_P = 0.05
E8_CKA_FRAMES = (10, 20, 50)
E8_PERMS = 10000
SERIES = ("#257de0", "#f47230", "#00b894")   # validated categorical slots 1-3 (light surface)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def effective_rank(z: np.ndarray) -> float:
    """exp(entropy) of the normalised singular values of the centred (R, L) matrix (Roy & Vetterli 2007)."""
    s = np.linalg.svd(z - z.mean(axis=0), compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA between (R, Lx) and (R, Ly) representations of the same R inputs."""
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    num = np.linalg.norm(y.T @ x) ** 2
    return float(num / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def _perm_p(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> float:
    r0 = abs(np.corrcoef(x, y)[0, 1])
    hits = sum(abs(np.corrcoef(x, rng.permutation(y))[0, 1]) >= r0 for _ in range(E8_PERMS))
    return float((hits + 1) / (E8_PERMS + 1))


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def e8_figures() -> dict[str, Path]:
    """Draw the three E8 figures from results/extensions/e8_geometry.json and e5_stride.json."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = json.loads((EXT_DIR / "e8_geometry.json").read_text(encoding="utf-8"))
    e5r = json.loads((EXT_DIR / "e5_stride.json").read_text(encoding="utf-8"))
    run = next(r for r in e5r["runs"] if r["name"] == d["checkpoint"])
    best, dt_ms = d["checkpoint"], d["frame_dt_ms"]
    rv, rs = d["effective_rank"]["val"], d["effective_rank"]["summary"]
    x = np.array(rv["frames"]) * dt_ms
    curve = run["val"]["rmse_curve"]["model"]
    figs: dict[str, Path] = {}

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 6.2), sharex=True, constrained_layout=True)
    for ax in (a1, a2):
        _style(ax)
    a1.plot(x, rv["open_loop"], color=SERIES[0], linewidth=2, label="open-loop rollout")
    a1.plot(x, rv["encoded_true"], color=SERIES[1], linewidth=2, label="encoder on true frames")
    a1.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right")
    a1.set_ylabel("effective rank of state latent", color=INK2, fontsize=10)
    a1.set_title(f"State-latent effective rank and open-loop error, validation ({best})", color=INK, fontsize=11, loc="left")
    a2.plot(x, curve, color=SERIES[0], linewidth=2)
    a2.axhline(E8_TAKEOFF_RMSE, color=INK2, linewidth=1, linestyle="--")
    a2.text(x[0], E8_TAKEOFF_RMSE, " 5% of web radius", va="bottom", fontsize=9, color=INK2)
    for f, lab in ((rs["collapse_frame"], "rank collapse"), (rs["rmse_takeoff_frame"], "RMSE takeoff")):
        if f is not None:
            for ax in (a1, a2):
                ax.axvline(f * dt_ms, color=INK2, linewidth=1, linestyle=":")
            a2.text(f * dt_ms, 0.0, f" {lab}", va="bottom", fontsize=9, color=INK2)
    a2.set_ylabel("model position RMSE / web radius", color=INK2, fontsize=10)
    a2.set_xlabel("time from contact (ms)", color=INK2, fontsize=10)
    figs["effective_rank"] = EXT_DIR / "e8_effective_rank.png"
    fig.savefig(figs["effective_rank"], dpi=150, facecolor="white")
    plt.close(fig)

    pca = d["material_pca"]
    pcs, expl, ids, corr = np.array(pca["pc_scores"]), pca["explained_variance_ratio"], pca["silks"], pca["correlations"]
    held = np.array([e["heldout"] for e in load_silks()])
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.1]})
    _style(b1)
    b1.scatter(pcs[~held, 0], pcs[~held, 1], s=60, color=SERIES[0], edgecolor="white", linewidth=1.5, label="training silk")
    b1.scatter(pcs[held, 0], pcs[held, 1], s=60, facecolor="white", edgecolor=SERIES[0], linewidth=2, label="held-out silk")
    for i, sid in enumerate(ids):
        b1.annotate(sid, pcs[i], xytext=(5, 4), textcoords="offset points", fontsize=8, color=INK2)
    b1.set_xlabel(f"PC1 ({100 * expl[0]:.0f}% of variance)", color=INK2, fontsize=10)
    b1.set_ylabel(f"PC2 ({100 * expl[1]:.0f}% of variance)", color=INK2, fontsize=10)
    b1.set_title("Material latent, 12 silks", color=INK, fontsize=11, loc="left")
    b1.legend(frameon=False, fontsize=9, labelcolor=INK2)
    _style(b2)
    qs = list(corr["PC1"])
    yy = np.arange(len(qs))
    for j, pc in enumerate(("PC1", "PC2")):
        b2.barh(yy + (j - 0.5) * 0.38, [corr[pc][q]["r"] for q in qs], height=0.34, color=SERIES[j], label=pc,
                edgecolor="white", linewidth=2)
    b2.axvline(0, color=INK2, linewidth=1)
    for t in (-E8_TRACK_R, E8_TRACK_R):
        b2.axvline(t, color=INK2, linewidth=1, linestyle="--")
    b2.set_yticks(yy, [q.replace("_", " ") for q in qs])
    b2.invert_yaxis()
    b2.set_xlim(-1, 1)
    b2.set_xlabel("Pearson r with PC score (dashed: |r| = 0.7)", color=INK2, fontsize=10)
    b2.set_title("Correlation of PC1 / PC2 with silk quantities", color=INK, fontsize=11, loc="left")
    b2.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")
    figs["material_pca"] = EXT_DIR / "e8_material_pca.png"
    fig.savefig(figs["material_pca"], dpi=150, facecolor="white")
    plt.close(fig)

    cka = d["cka"]
    fig, ax = plt.subplots(figsize=(6.5, 5.0), constrained_layout=True)
    _style(ax)
    xf = np.array(E8_CKA_FRAMES) * dt_ms
    for j, (name, lab) in enumerate((("open_loop", "open-loop latent vs its frame 0"),
                                     ("encoded_true", "encoder on true frames vs frame 0"),
                                     ("open_loop_vs_encoded_same_frame", "open-loop vs encoder, same frame"))):
        ax.plot(xf, [cka[name][str(f)] for f in E8_CKA_FRAMES], color=SERIES[j], linewidth=2, marker="o",
                markersize=8, markeredgecolor="white", markeredgewidth=2, label=lab)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(xf)
    ax.set_xlabel("time from contact (ms)", color=INK2, fontsize=10)
    ax.set_ylabel("linear CKA", color=INK2, fontsize=10)
    ax.set_title(f"State-latent similarity across horizon, validation ({best})", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left", bbox_to_anchor=(0.0, -0.16))
    figs["cka"] = EXT_DIR / "e8_cka.png"
    fig.savefig(figs["cka"], dpi=150, facecolor="white")
    plt.close(fig)
    return figs


def e8() -> None:
    import torch

    from evaluate import strided_frames
    from train import load_checkpoint, load_dataset

    t0 = time.perf_counter()
    e5r = json.loads((EXT_DIR / "e5_stride.json").read_text(encoding="utf-8"))
    best = e5r["best_checkpoint"]["name"]
    run = next(r for r in e5r["runs"] if r["name"] == best)
    append_run_log(
        f"- {utc_stamp()} E8 start (representation geometry) on {best} (k={run['stride']}, latent {run['latent']}; "
        f"{e5r['best_checkpoint']['rule']}). Pre-stated: collapse = open-loop effective rank first below "
        f"{E8_COLLAPSE_FRAC:.0%} of its frame-0 value; RMSE takeoff = first frame with val RMSE / web radius > "
        f"{E8_TAKEOFF_RMSE}; they coincide if within one model step; a PC 'tracks' a quantity if |r| >= {E8_TRACK_R} and "
        f"permutation p < {E8_TRACK_P} ({E8_PERMS} permutations, seed {SEED}); trade-off score = z(extensibility) - "
        f"z(strength) over the 12 silks.")
    model, norm, ck = load_checkpoint(CKPT_DIR / f"{best}.pt")
    stride = int(ck["train_config"]["stride"])
    ds = load_dataset()
    splits = {k: np.asarray(v, dtype=np.int64) for k, v in ck["splits"].items()}
    fr = strided_frames(stride)
    dt_ms = e5r["frame_dt_ms"]

    def latents(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(norm.features(np.asarray(ds.features[rows][:, fr])).astype(np.float32))
        mat = torch.from_numpy(norm.material(ds.material[rows]).astype(np.float32))
        drop = torch.from_numpy(norm.drop(ds.drop[rows]).astype(np.float32))
        with torch.no_grad():
            enc = model.encode(x)                                           # (R, S, L) encoder on true frames
            ol = model.rollout(enc[:, 0], model.material(mat), drop, fr.size - 1)   # (R, S, L) open-loop
        return ol.numpy().astype(np.float64), enc.numpy().astype(np.float64)

    # 1. effective rank across horizon
    rank_out = {}
    for split in ("val", "test"):
        ol, enc = latents(splits[split])
        rank_out[split] = {"frames": fr.tolist(),
                           "open_loop": [effective_rank(ol[:, j]) for j in range(fr.size)],
                           "encoded_true": [effective_rank(enc[:, j]) for j in range(fr.size)],
                           "rows": int(splits[split].size)}
        if split == "val":
            ol_val, enc_val = ol, enc
    rv = rank_out["val"]
    er = np.array(rv["open_loop"])
    below = np.flatnonzero(er < E8_COLLAPSE_FRAC * er[0])
    collapse_frame = int(fr[below[0]]) if below.size else None
    curve = np.array(run["val"]["rmse_curve"]["model"])
    over = np.flatnonzero(curve > E8_TAKEOFF_RMSE)
    takeoff_frame = int(fr[over[0]]) if over.size else None
    coincide = (collapse_frame is not None and takeoff_frame is not None
                and abs(collapse_frame - takeoff_frame) <= stride)
    w50 = fr <= 50
    rank_out["summary"] = {
        "frame0": float(er[0]), "min_frames_0_50": float(er[w50].min()), "max_frames_0_50": float(er[w50].max()),
        "at_frame_50": float(er[50 // stride]), "encoded_true_at_frame_50": float(rv["encoded_true"][50 // stride]),
        "collapse_frame": collapse_frame, "rmse_takeoff_frame": takeoff_frame, "coincide": coincide,
        "latent_width": run["latent"]}

    # 2. material latent PCA over the 12 silks
    silks = load_silks()
    ids = [e["id"] for e in silks]
    mats = np.array([ds.material[np.flatnonzero(ds.silk == sid)[0]] for sid in ids])
    with torch.no_grad():
        m = model.material_encoder(torch.from_numpy(norm.material(mats).astype(np.float32))).numpy().astype(np.float64)
    mc = m - m.mean(axis=0)
    u, s, vt = np.linalg.svd(mc, full_matrices=False)
    pcs = mc @ vt[:2].T
    expl = (s ** 2 / (s ** 2).sum()).tolist()
    strength = np.array([e["measured"]["strength"] for e in silks])
    ext = np.array([e["measured"]["strain"] for e in silks])
    z = lambda a: (a - a.mean()) / a.std()
    quantities = {f: np.array([e[f] for e in silks]) for f in ("E1", "yield_strain", "E2", "failure_strain")}
    quantities.update({"measured_strength": strength, "measured_extensibility": ext,
                       "tradeoff_score": z(ext) - z(strength)})
    rng = np.random.default_rng(SEED)
    corr = {}
    for pc in (0, 1):
        corr[f"PC{pc + 1}"] = {}
        for q, vals in quantities.items():
            r = float(np.corrcoef(pcs[:, pc], vals)[0, 1])
            p = _perm_p(pcs[:, pc], vals, rng)
            corr[f"PC{pc + 1}"][q] = {"r": r, "perm_p": p, "tracks": abs(r) >= E8_TRACK_R and p < E8_TRACK_P}
    pca_out = {"silks": ids, "explained_variance_ratio": expl, "pc_scores": pcs.tolist(), "correlations": corr,
               "strength_vs_extensibility": {"pearson": float(np.corrcoef(strength, ext)[0, 1]), "n": len(ids)},
               "caveat": "the material encoder's input is exactly the four law parameters, so a PC tracking a law "
                         "parameter is expected by construction, not rediscovered from dynamics; n = 12 silks"}

    # 3. CKA between the state latent at frame 0 and later frames
    cka_out = {}
    for name, arr in (("open_loop", ol_val), ("encoded_true", enc_val)):
        cka_out[name] = {str(f): linear_cka(arr[:, 0], arr[:, f // stride]) for f in E8_CKA_FRAMES}
    cka_out["open_loop_vs_encoded_same_frame"] = {str(f): linear_cka(ol_val[:, f // stride], enc_val[:, f // stride])
                                                  for f in E8_CKA_FRAMES}
    cka_out["split"] = "val"

    out = {"checkpoint": best, "stride": stride, "latent": run["latent"], "frame_dt_ms": dt_ms,
           "prestated": {"collapse_frac": E8_COLLAPSE_FRAC, "takeoff_rmse": E8_TAKEOFF_RMSE, "track_r": E8_TRACK_R,
                         "track_p": E8_TRACK_P, "permutations": E8_PERMS},
           "effective_rank": rank_out, "material_pca": pca_out, "cka": cka_out,
           "wall_s": time.perf_counter() - t0}
    _write("e8_geometry.json", out)
    figs = e8_figures()
    out["figures"] = {k: str(v.relative_to(ROOT).as_posix()) for k, v in figs.items()}
    _write("e8_geometry.json", out)
    rs = rank_out["summary"]
    tracked = [f"{pc}~{q} (r={v['r']:+.2f}, p={v['perm_p']:.3f})" for pc in corr for q, v in corr[pc].items() if v["tracks"]]
    to = corr["PC1"]["tradeoff_score"], corr["PC2"]["tradeoff_score"]
    append_run_log(
        f"- {utc_stamp()} **E8 (representation geometry)** — (1) open-loop effective rank {rs['frame0']:.1f} at contact, "
        f"range {rs['min_frames_0_50']:.1f}–{rs['max_frames_0_50']:.1f} over frames 0–50, {rs['at_frame_50']:.1f} at frame "
        f"50 (encoder on true frames {rs['encoded_true_at_frame_50']:.1f}); collapse frame {rs['collapse_frame']}, RMSE "
        f"takeoff frame {rs['rmse_takeoff_frame']}, coincide: {rs['coincide']}. (2) material PCA explained variance "
        f"PC1 {expl[0]:.2f}, PC2 {expl[1]:.2f}; trade-off score r = {to[0]['r']:+.2f} (PC1, p={to[0]['perm_p']:.3f}), "
        f"{to[1]['r']:+.2f} (PC2, p={to[1]['perm_p']:.3f}); strength vs extensibility across the 12 silks r = "
        f"{pca_out['strength_vs_extensibility']['pearson']:+.2f}; tracking (|r|>={E8_TRACK_R}, p<{E8_TRACK_P}): "
        f"{', '.join(tracked) or 'none'}. (3) CKA open-loop frame 0 vs frames {list(E8_CKA_FRAMES)}: "
        + ", ".join(f"{cka_out['open_loop'][str(f)]:.3f}" for f in E8_CKA_FRAMES)
        + "; encoder on true frames: " + ", ".join(f"{cka_out['encoded_true'][str(f)]:.3f}" for f in E8_CKA_FRAMES)
        + " — **RECORDED**")


# ----------------------------------------------------------------------- E9

# Fixed before fitting (no tuning on validation): NumPy gradient boosting (no new dependency).
E9_GBT = {"rounds": 200, "learning_rate": 0.05, "depth": 3, "min_leaf": 5}
E9_RIDGE_ALPHA = 1.0
E9_FEATURES = ("E1", "yield_strain", "E2", "failure_strain", "drop_mass", "drop_height",
               "landing_x_over_radius", "landing_y_over_radius")


def _tree_fit(x: np.ndarray, r: np.ndarray, w: np.ndarray, depth: int, min_leaf: int):
    """Least-squares regression tree on residuals r; leaf value sum(r) / sum(w) (w = 1 for squared
    loss, p(1-p) for logistic). Returns ('leaf', v) or ('split', feature, threshold, left, right)."""
    n = r.size
    leaf = ("leaf", float(r.sum() / max(w.sum(), 1e-12)))
    if depth == 0 or n < 2 * min_leaf:
        return leaf
    best = None
    tot = r.sum()
    for j in range(x.shape[1]):
        order = np.argsort(x[:, j], kind="mergesort")
        xs, rs = x[order, j], r[order]
        cs = np.cumsum(rs)
        i = np.arange(min_leaf, n - min_leaf + 1)   # left size; split between sorted i-1 and i
        i = i[xs[i - 1] != xs[i]]
        if i.size == 0:
            continue
        gain = cs[i - 1] ** 2 / i + (tot - cs[i - 1]) ** 2 / (n - i)
        k = int(np.argmax(gain))
        if best is None or gain[k] > best[0]:
            best = (float(gain[k]), j, 0.5 * (xs[i[k] - 1] + xs[i[k]]))
    if best is None or best[0] <= tot ** 2 / n + 1e-12:
        return leaf
    _, j, thr = best
    m = x[:, j] <= thr
    return ("split", j, thr, _tree_fit(x[m], r[m], w[m], depth - 1, min_leaf),
            _tree_fit(x[~m], r[~m], w[~m], depth - 1, min_leaf))


def _tree_predict(t, x: np.ndarray) -> np.ndarray:
    if t[0] == "leaf":
        return np.full(x.shape[0], t[1])
    _, j, thr, lt, rt = t
    m = x[:, j] <= thr
    out = np.empty(x.shape[0])
    out[m] = _tree_predict(lt, x[m])
    out[~m] = _tree_predict(rt, x[~m])
    return out


def gbt_fit(x: np.ndarray, y: np.ndarray, logistic: bool = False) -> tuple[float, list]:
    """Gradient boosting: squared loss (regression) or logistic loss (binary y in {0, 1})."""
    p = E9_GBT
    f0 = float(np.log(y.mean() / (1 - y.mean()))) if logistic else float(y.mean())
    f = np.full(y.size, f0)
    trees = []
    for _ in range(p["rounds"]):
        if logistic:
            prob = 1.0 / (1.0 + np.exp(-f))
            r, w = y - prob, prob * (1 - prob)
        else:
            r, w = y - f, np.ones_like(y)
        t = _tree_fit(x, r, w, p["depth"], p["min_leaf"])
        trees.append(t)
        f += p["learning_rate"] * _tree_predict(t, x)
    return f0, trees


def gbt_predict(model: tuple[float, list], x: np.ndarray) -> np.ndarray:
    f0, trees = model
    return f0 + E9_GBT["learning_rate"] * sum(_tree_predict(t, x) for t in trees)


def e9() -> None:
    import torch

    from evaluate import auc, ttf_metrics
    from train import CHECKPOINT_DIR, load_dataset

    t0 = time.perf_counter()
    append_run_log(
        f"- {utc_stamp()} E9 start (tabular baseline from initial conditions): features {list(E9_FEATURES)}; target "
        f"first-rupture frame (fit and scored on rupturing rollouts only) and survives-or-fails (AUC); stage-2 splits read "
        f"from checkpoints/model.pt. Fixed before fitting, not tuned: NumPy gradient-boosted trees {E9_GBT} (squared loss; "
        f"logistic loss for the binary) and ridge alpha {E9_RIDGE_ALPHA} on standardised features (ridge on the 0/1 label "
        f"as the binary score). No new dependency.")
    ds = load_dataset()
    ck = torch.load(CHECKPOINT_DIR / "model.pt", weights_only=False)
    splits = {k: np.asarray(v, dtype=np.int64) for k, v in ck["splits"].items()}
    web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    xy = np.asarray(web["rest_pos"])[:, :2] / web["web_radius"]
    feats = np.concatenate([ds.material, ds.drop[:, :2], xy[ds.drop[:, 2].astype(np.int64)]], axis=1)
    fr = ds.first_rupture.astype(np.float64)
    tr = splits["train"]
    rupt_tr = tr[fr[tr] >= 0]
    baseline = float(fr[rupt_tr].mean())
    mu, sd = feats[tr].mean(axis=0), feats[tr].std(axis=0) + 1e-12
    xs = (feats - mu) / sd

    reg = {"gbt": gbt_fit(feats[rupt_tr], fr[rupt_tr]),
           "ridge": _ridge(xs[rupt_tr], fr[rupt_tr], E9_RIDGE_ALPHA)}
    yb = (fr >= 0).astype(np.float64)
    clf = {"gbt": gbt_fit(feats[tr], yb[tr], logistic=True),
           "ridge": _ridge(xs[tr], yb[tr], E9_RIDGE_ALPHA)}

    def pred_reg(name: str, rows: np.ndarray) -> np.ndarray:
        return gbt_predict(reg["gbt"], feats[rows]) if name == "gbt" else _predict(xs[rows], reg["ridge"])

    def pred_clf(name: str, rows: np.ndarray) -> np.ndarray:
        return gbt_predict(clf["gbt"], feats[rows]) if name == "gbt" else _predict(xs[rows], clf["ridge"])

    res: dict = {}
    for split in ("train", "val", "test"):
        rows = splits[split]
        res[split] = {}
        for name in ("gbt", "ridge"):
            m = ttf_metrics(ds.first_rupture[rows], pred_reg(name, rows), baseline)
            res[split][name] = {"mae_frames": m["mae"], "baseline_mae_frames": m["baseline_mae"],
                                "n_ruptured": m["n_ruptured"], "n_rollouts": int(rows.size),
                                "relative_improvement": m["relative_improvement"],
                                "signed_mean_error_frames": m["signed_mean_error"],
                                "auc_survive_fail": auc(yb[rows] > 0, pred_clf(name, rows))}
    per_silk = {}
    for sid in sorted(set(ds.silk[splits["test"]].tolist())):
        rows = splits["test"][ds.silk[splits["test"]] == sid]
        per_silk[sid] = {name: {**{k: v for k, v in ttf_metrics(ds.first_rupture[rows], pred_reg(name, rows), baseline).items()
                                   if k in ("mae", "baseline_mae", "n_ruptured")},
                                "auc": auc(yb[rows] > 0, pred_clf(name, rows))} for name in ("gbt", "ridge")}
    dt_ms = _frame_dt_ms()
    out = {"features": list(E9_FEATURES), "gbt_params": E9_GBT, "ridge_alpha": E9_RIDGE_ALPHA,
           "baseline_mean_first_rupture": baseline, "train_rupturing_rollouts": int(rupt_tr.size),
           "splits_from": "checkpoints/model.pt (stage 2)", "results": res, "test_per_silk": per_silk,
           "frame_dt_ms": dt_ms, "wall_s": time.perf_counter() - t0,
           "note": "train-split numbers are in-sample fit, reported only to show capacity; MAE over rupturing rollouts only"}
    _write("e9_tabular.json", out)

    def cell(split: str, name: str) -> str:
        r = res[split][name]
        return (f"{name} MAE {r['mae_frames']:.2f} frames ({r['mae_frames'] * dt_ms:.2f} ms) vs baseline "
                f"{r['baseline_mae_frames']:.2f} (n={r['n_ruptured']}), AUC {_f(r['auc_survive_fail'], '.3f')}")
    append_run_log(
        f"- {utc_stamp()} **E9 (tabular baseline from initial conditions)** — validation: {cell('val', 'gbt')}; "
        f"{cell('val', 'ridge')}. Held-out silks: {cell('test', 'gbt')}; {cell('test', 'ridge')}. "
        f"Wall {out['wall_s']:.0f} s — **RECORDED**")


EXPERIMENTS = {"E1": e1, "E2": e2, "E3": e3, "E4": e4, "E5": e5, "E6": e6, "E8": e8, "E9": e9}

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    EXPERIMENTS[sys.argv[1]]()
