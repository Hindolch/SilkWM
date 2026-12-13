"""Stage 2 evaluation: the four numbers, gates 2-4, saved rollouts for stage 3.

    python src/evaluate.py

Definitions (all from contact = frame 0, the frame the payload lands):
  * Open-loop: encode frame 0 only, roll the latent forward with the transition for 119
    steps, read the heads at every step.
  * Predicted first-rupture frame: the first frame whose predicted countdown is <= 0.5
    (the countdown reaches zero); if it never does, 119 + the countdown at frame 119.
  * Time-to-failure MAE: |predicted - actual first-rupture frame| over rollouts that
    actually rupture; n is reported beside every MAE. Baseline: always predict the mean
    first-rupture frame of the rupturing training rollouts.
  * Survives-or-fails AUC: label = rollout ruptures within 120 frames; score = max over
    the open-loop rollout of the predicted probability of rupture within 60 frames.
  * Rollout error: open-loop node-position RMSE at horizon h (frame h from contact),
    pooled over rollouts and nodes, as a fraction of web radius.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from contract import RESULTS_DIR, SEED, T_FRAMES, WEB_JSON, append_run_log, utc_stamp
from materials import load_silks, make_material_law, silk_law_params
from model import WorldModel
from train import CHECKPOINT_DIR, Dataset, Normaliser, load_checkpoint, load_dataset

log = logging.getLogger("evaluate")

HORIZONS: tuple[int, ...] = (1, 5, 10, 20, 50)
COUNTDOWN_ZERO: float = 0.5
GATE2_REL: float = 0.20
GATE3_FRAC: float = 0.05
ROLLOUT_OUT: Path = RESULTS_DIR / "rollouts"


def strided_frames(stride: int = 1) -> np.ndarray:
    """Frames visited by an open-loop rollout from contact at the given stride: 0, k, 2k, ..."""
    return np.arange(0, T_FRAMES, stride)


@torch.no_grad()
def open_loop(model: WorldModel, norm: Normaliser, ds: Dataset, rows: np.ndarray,
              stride: int = 1) -> dict[str, np.ndarray]:
    """Open-loop predictions from frame 0 for the given rollouts, one step per `stride` frames.

    Arrays are (R, S, ...) with S = len(strided_frames(stride)); S = T_FRAMES at stride 1.
    """
    steps = strided_frames(stride).size
    x0 = torch.from_numpy(norm.features(np.asarray(ds.features[rows, 0])).astype(np.float32))
    mat = torch.from_numpy(norm.material(ds.material[rows]).astype(np.float32))
    drop = torch.from_numpy(norm.drop(ds.drop[rows]).astype(np.float32))
    z = model.rollout(model.encode(x0), model.material(mat), drop, steps - 1)
    out = model.read(z)
    res: dict[str, np.ndarray] = {}
    if "ttf" in out:
        res["ttf"] = out["ttf"].numpy()
        res["event_prob"] = torch.sigmoid(out["event_logit"]).numpy()
    if "pos" in out:
        n3 = 3 * ds.n_nodes
        pos = out["pos"].numpy() * norm.feat_std[:n3] + norm.feat_mean[:n3]
        res["pos"] = pos.reshape(len(rows), steps, ds.n_nodes, 3)
    return res


def predicted_first_rupture(ttf: np.ndarray) -> np.ndarray:
    """(R, S) countdown -> (R,) predicted first-rupture step (float); a frame at stride 1."""
    hit = ttf <= COUNTDOWN_ZERO
    first = np.argmax(hit, axis=1).astype(np.float64)
    never = ~hit.any(axis=1)
    first[never] = (ttf.shape[1] - 1) + ttf[never, -1]
    return first


def ttf_metrics(true_fr: np.ndarray, pred_fr: np.ndarray, baseline: float) -> dict:
    """MAE and signed error on rupturing rollouts, beside the mean-predictor baseline."""
    m = true_fr >= 0
    n = int(m.sum())
    if n == 0:
        return {"n_ruptured": 0, "mae": None, "signed_mean_error": None, "baseline_mae": None,
                "baseline_signed_mean_error": None, "relative_improvement": None}
    err = pred_fr[m] - true_fr[m]
    berr = baseline - true_fr[m]
    mae, bmae = float(np.abs(err).mean()), float(np.abs(berr).mean())
    return {"n_ruptured": n, "n_rollouts": int(true_fr.size), "mae": mae, "signed_mean_error": float(err.mean()),
            "baseline_mae": bmae, "baseline_signed_mean_error": float(berr.mean()),
            "relative_improvement": float(1.0 - mae / bmae) if bmae > 0 else None}


def auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """ROC AUC by the Mann-Whitney statistic with midranks; None if one class only."""
    labels = labels.astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size)
    s = scores[order]
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def rmse_by_horizon(pred: np.ndarray, true: np.ndarray, radius: float) -> np.ndarray:
    """(R, T, N, 3) pairs -> (T,) RMSE of node position / radius, pooled over R and N."""
    d2 = ((pred - true) ** 2).sum(axis=-1)
    return np.sqrt(d2.mean(axis=(0, 2))) / radius


def evaluate_split(model: WorldModel, norm: Normaliser, ds: Dataset, rows: np.ndarray,
                   baseline: float, radius: float, stride: int = 1) -> tuple[dict, dict[str, np.ndarray]]:
    """Metrics in frames from contact; at stride k the predicted step is converted to k * step."""
    pred = open_loop(model, norm, ds, rows, stride)
    true_fr = ds.first_rupture[rows]
    out: dict = {"rollouts": int(rows.size), "ruptured": int((true_fr >= 0).sum())}
    if "ttf" in pred:
        pf = stride * predicted_first_rupture(pred["ttf"])
        pred["pred_first_rupture"] = pf
        out["ttf"] = ttf_metrics(true_fr, pf, baseline)
        out["auc_survive_fail"] = auc(true_fr >= 0, pred["event_prob"].max(axis=1))
    if "pos" in pred:
        n3 = 3 * ds.n_nodes
        fr = strided_frames(stride)
        true_pos = np.asarray(ds.features[rows][:, fr, :n3]).reshape(rows.size, fr.size, ds.n_nodes, 3)
        curve = rmse_by_horizon(pred["pos"], true_pos, radius)
        out["rmse_curve"] = curve.tolist()   # per step; step j is frame j * stride
        out["rmse_at"] = {str(h): float(curve[h // stride]) for h in HORIZONS if h % stride == 0}
    return out, pred


def evaluate_checkpoint(path: Path, splits_to_eval: tuple[str, ...] = ("val", "test")) -> dict:
    """Evaluate a checkpoint on its own recorded splits (used by stage 4 as well)."""
    model, norm, ck = load_checkpoint(path)
    ds = load_dataset()
    web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    splits = {k: np.asarray(v, dtype=np.int64) for k, v in ck["splits"].items()}
    tr = ds.first_rupture[splits["train"]]
    baseline = float(tr[tr >= 0].mean())
    res = {"baseline_mean_first_rupture": baseline, "train_rupturing_rollouts": int((tr >= 0).sum())}
    for s in splits_to_eval:
        res[s], _ = evaluate_split(model, norm, ds, splits[s], baseline, web["web_radius"],
                                   int(ck["train_config"].get("stride", 1)))
    return res


def measure_speedup(model: WorldModel, norm: Normaliser, ds: Dataset, row: int) -> dict:
    """Wall clock per frame: simulator vs latent rollout, same process, batch of 1."""
    from simulate import DropConfig, SimConfig, make_load_case, settle, simulate
    from web import build_web

    cal = json.loads((WEB_JSON.parent / "calibration.json").read_text(encoding="utf-8"))
    s = cal["sim"]
    sim = SimConfig(dt=s["dt"], substeps=s["substeps"], damping=s["damping"])
    silk = next(e for e in load_silks() if e["id"] == ds.silk[row])
    web = build_web()
    law = make_material_law(s["law_kind"], silk_law_params(silk))
    settled, _, _ = settle(web, law, sim, 60_000)
    m, h, n = ds.drop[row]
    case = make_load_case("drop", DropConfig(float(m), float(h), int(n)))
    t0 = time.perf_counter()
    simulate(web, law, sim, settled, [case], record=True)
    sim_s = (time.perf_counter() - t0) / (T_FRAMES - 1)
    rows = np.array([row])
    open_loop(model, norm, ds, rows)  # warm-up
    reps = 20
    t0 = time.perf_counter()
    for _ in range(reps):
        open_loop(model, norm, ds, rows)
    model_s = (time.perf_counter() - t0) / reps / (T_FRAMES - 1)
    return {"sim_s_per_frame": sim_s, "model_s_per_frame": model_s, "speedup": sim_s / model_s,
            "rollout": ds.files[row], "note": "batch of 1, same process; simulator excludes the pre-drop settle, "
            "model time includes encoding frame 0 and decoding positions"}


def material_latent_figure(model: WorldModel, norm: Normaliser, path: Path) -> dict:
    """2D PCA of the material latent for all 12 silks; held-out silks marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    silks = load_silks()
    mats = np.array([[e["E1"], e["yield_strain"], e["E2"], e["failure_strain"]] for e in silks])
    with torch.no_grad():
        lat = model.material_encoder(torch.from_numpy(norm.material(mats).astype(np.float32))).numpy()
    c = lat - lat.mean(axis=0)
    u, sv, vt = np.linalg.svd(c, full_matrices=False)
    pc = c @ vt[:2].T
    explained = (sv**2 / (sv**2).sum())[:2]
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=150)
    train = np.array([not e["heldout"] for e in silks])
    ax.scatter(pc[train, 0], pc[train, 1], s=36, color="#4a6fa5", label="training silk", zorder=3)
    ax.scatter(pc[~train, 0], pc[~train, 1], s=70, facecolors="none", edgecolors="#222222", linewidths=1.6,
               label="held-out silk", zorder=4)
    for e, (x, y) in zip(silks, pc):
        ax.annotate(e["id"], (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7, color="#333333")
    ax.set_xlabel(f"PC1 ({100 * explained[0]:.0f}% of variance)")
    ax.set_ylabel(f"PC2 ({100 * explained[1]:.0f}% of variance)")
    ax.set_title("Material latent (16-d), PCA projection", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return {"path": str(path.relative_to(RESULTS_DIR.parent)).replace("\\", "/"),
            "explained_variance_pc1_pc2": explained.tolist(),
            "coords": {e["id"]: p.tolist() for e, p in zip(silks, pc)}}


def save_paired_rollouts(ds: Dataset, rows: np.ndarray, pred: dict[str, np.ndarray], heldout: bool) -> list[str]:
    ROLLOUT_OUT.mkdir(parents=True, exist_ok=True)
    names = []
    for i, r in enumerate(rows):
        with np.load(_rollout_path(ds.files[r])) as z:
            sim = {k: z[k] for k in z.files}
        name = Path(ds.files[r]).stem + ".npz"
        np.savez_compressed(
            ROLLOUT_OUT / name,
            sim_pos=sim["pos"], sim_strain=sim["strain"], sim_ruptured=sim["ruptured"],
            model_pos=pred["pos"][i].astype(np.float32),
            model_ttf=pred["ttf"][i].astype(np.float32) if "ttf" in pred else np.zeros(0, np.float32),
            model_event_prob=pred["event_prob"][i].astype(np.float32) if "ttf" in pred else np.zeros(0, np.float32),
            pred_first_rupture=np.float32(pred["pred_first_rupture"][i]) if "ttf" in pred else np.float32(np.nan),
            true_first_rupture=np.int32(sim["first_rupture"]),
            material=sim["material"], drop=sim["drop"], silk=np.array(ds.silk[r]), heldout=np.bool_(heldout),
        )
        names.append(name)
    return names


def _rollout_path(name: str) -> Path:
    from contract import HELDOUT_DIR, TRAIN_DIR
    p = TRAIN_DIR / name
    return p if p.exists() else HELDOUT_DIR / name


def _fmt(v: float | None, spec: str = ".2f") -> str:
    return "n/a" if v is None else format(v, spec)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(4)
    ck_path = CHECKPOINT_DIR / "model.pt"
    model, norm, ck = load_checkpoint(ck_path)
    ds = load_dataset()
    web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    radius = web["web_radius"]
    splits = {k: np.asarray(v, dtype=np.int64) for k, v in ck["splits"].items()}
    tr = ds.first_rupture[splits["train"]]
    baseline = float(tr[tr >= 0].mean())
    metrics: dict = {"seed": SEED, "generated": utc_stamp(), "checkpoint": "checkpoints/model.pt",
                     "definitions": __doc__.split("Definitions", 1)[1].strip(),
                     "splits": {k: int(v.size) for k, v in splits.items()},
                     "baseline_mean_first_rupture": baseline,
                     "train_rupturing_rollouts": int((tr >= 0).sum()),
                     "gate1": ck["gate1"], "training_wall_s": ck["wall_s"], "fallbacks": [], "findings": []}

    # ---- validation first: gates 2 and 3 are settled before held-out numbers exist
    val, val_pred = evaluate_split(model, norm, ds, splits["val"], baseline, radius)
    metrics["val"] = val
    t = val["ttf"]
    gate2 = t["mae"] is not None and t["mae"] <= (1 - GATE2_REL) * t["baseline_mae"]
    append_run_log(
        f"- {utc_stamp()} **Gate 2 (anticipation)** — validation time-to-failure MAE {_fmt(t['mae'])} frames vs "
        f"mean-predictor baseline {_fmt(t['baseline_mae'])} (relative improvement "
        f"{_fmt(t['relative_improvement'], '.3f')}, need >=0.20), n = {t['n_ruptured']} ruptured validation "
        f"rollouts of {val['rollouts']}; signed mean error {_fmt(t['signed_mean_error'])} (baseline "
        f"{_fmt(t['baseline_signed_mean_error'])}); survives-or-fails AUC {_fmt(val['auc_survive_fail'], '.3f')} "
        f"over {val['rollouts']} rollouts — **{'PASS' if gate2 else 'FAIL'}**")
    if not gate2:
        metrics["fallbacks"].append("FALLBACK: no-anticipation")
        append_run_log(f"- {utc_stamp()} FALLBACK: no-anticipation (stage 3 renders the strain-field comparison "
                       "instead of the countdown)")
    metrics["gate2"] = {"pass": bool(gate2), "required_relative_improvement": GATE2_REL}

    curve = np.asarray(val["rmse_curve"])
    gate3 = bool(curve[10] < GATE3_FRAC)
    under = curve < GATE3_FRAC
    prefix = int(T_FRAMES if under.all() else np.argmin(under))  # frames 0..prefix-1 stay under 5%
    metrics["gate3"] = {"pass": gate3, "rmse_at_10": float(curve[10]), "threshold": GATE3_FRAC}
    # Gate 3 fallback: render only the longest prefix that stays under 5% of web radius.
    metrics["render_frames"] = T_FRAMES if gate3 else prefix
    append_run_log(
        f"- {utc_stamp()} **Gate 3 (rollout usable)** — open-loop RMSE / web radius on validation at h=1,5,10,20,50: "
        + ", ".join(f"{curve[h]:.4f}" for h in HORIZONS)
        + f"; at 10 frames {curve[10]:.4f} (need <0.05); longest horizon under 5%: "
        f"{'all 119' if under.all() else prefix - 1} frames; render_frames={metrics['render_frames']} — "
        f"**{'PASS' if gate3 else 'FAIL'}**")

    # ---- held-out silks: computed and recorded whatever they say
    test, test_pred = evaluate_split(model, norm, ds, splits["test"], baseline, radius)
    metrics["test"] = test
    tt = test["ttf"]
    beats = tt["mae"] is not None and tt["mae"] < tt["baseline_mae"]
    per_silk = {}
    for sid in sorted(set(ds.silk[splits["test"]].tolist())):
        sel = ds.silk[splits["test"]] == sid
        per_silk[sid] = ttf_metrics(ds.first_rupture[splits["test"]][sel], test_pred["pred_first_rupture"][sel], baseline)
        per_silk[sid]["auc_survive_fail"] = auc(ds.first_rupture[splits["test"]][sel] >= 0,
                                                test_pred["event_prob"].max(axis=1)[sel])
    metrics["test_per_silk"] = per_silk
    if not beats:
        metrics["findings"].append("FINDING: no cross-material generalisation")
    append_run_log(
        f"- {utc_stamp()} **Gate 4 (held-out honesty)** — held-out silks "
        + ", ".join(sorted(per_silk)) + f": time-to-failure MAE {_fmt(tt['mae'])} frames vs baseline "
        f"{_fmt(tt['baseline_mae'])}, n = {tt['n_ruptured']} ruptured held-out rollouts of {test['rollouts']}; "
        f"signed mean error {_fmt(tt['signed_mean_error'])}; survives-or-fails AUC "
        f"{_fmt(test['auc_survive_fail'], '.3f')} over {test['rollouts']} rollouts; per silk: "
        + "; ".join(f"{s} MAE {_fmt(v['mae'])} (n={v['n_ruptured']}), AUC {_fmt(v['auc_survive_fail'], '.3f')}"
                    for s, v in per_silk.items())
        + f" — **RECORDED{'' if beats else '; FINDING: no cross-material generalisation'}**")
    if not beats:
        append_run_log(f"- {utc_stamp()} FINDING: no cross-material generalisation")

    # ---- speedup, figure, saved rollouts
    row = int(splits["test"][0])
    metrics["speedup"] = measure_speedup(model, norm, ds, row)
    try:
        metrics["material_latent"] = material_latent_figure(model, norm, RESULTS_DIR / "material_latent.png")
    except ImportError as exc:  # matplotlib missing: figure is optional
        metrics["material_latent"] = {"skipped": str(exc)}
    names = save_paired_rollouts(ds, splits["test"], test_pred, heldout=True)
    vrows = splits["val"]
    metrics["saved_rollouts"] = {"heldout": names,
                                 "val": save_paired_rollouts(ds, vrows, val_pred, heldout=False)}
    rupt = np.flatnonzero(ds.first_rupture[splits["test"]] >= 0)
    if rupt.size and "pred_first_rupture" in test_pred:
        gap = np.abs(test_pred["pred_first_rupture"][rupt] - ds.first_rupture[splits["test"]][rupt])
        best = int(rupt[int(np.argmin(gap))])
        r = int(splits["test"][best])
        metrics["shot4"] = {"rollout": Path(ds.files[r]).stem, "silk": str(ds.silk[r]), "heldout": True,
                            "predicted_first_rupture": float(test_pred["pred_first_rupture"][best]),
                            "actual_first_rupture": int(ds.first_rupture[r]),
                            "rule": "held-out rollout with the smallest |predicted - actual| first-rupture frame"}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8", newline="\n")
    write_results_md(metrics)
    append_run_log(f"- {utc_stamp()} Stage 2 metrics written: results/metrics.json, results/results.md; speedup "
                   f"{metrics['speedup']['speedup']:.0f}x ({metrics['speedup']['sim_s_per_frame'] * 1e3:.1f} ms vs "
                   f"{metrics['speedup']['model_s_per_frame'] * 1e3:.3f} ms per frame)")


def write_results_md(m: dict) -> None:
    v, t = m["val"], m["test"]
    lines = [
        "# Results — silk world model MVP",
        "",
        f"Generated {m['generated']} from `checkpoints/model.pt` (seed {m['seed']}). All numbers computed in this run.",
        "",
        "| # | Number | Model | Baseline | n |",
        "| --- | --- | --- | --- | --- |",
        f"| 1 | Validation time-to-failure MAE (frames, from contact) | {_fmt(v['ttf']['mae'])} "
        f"(signed {_fmt(v['ttf']['signed_mean_error'])}) | {_fmt(v['ttf']['baseline_mae'])} (always training mean "
        f"{m['baseline_mean_first_rupture']:.1f}) | {v['ttf']['n_ruptured']} ruptured of {v['rollouts']} |",
        f"| 1b | Validation survives-or-fails AUC | {_fmt(v['auc_survive_fail'], '.3f')} | 0.5 (chance) | {v['rollouts']} |",
        f"| 2 | **Held-out-silk time-to-failure MAE (frames)** | **{_fmt(t['ttf']['mae'])}** "
        f"(signed {_fmt(t['ttf']['signed_mean_error'])}) | {_fmt(t['ttf']['baseline_mae'])} | "
        f"{t['ttf']['n_ruptured']} ruptured of {t['rollouts']} |",
        f"| 2b | **Held-out-silk survives-or-fails AUC** | **{_fmt(t['auc_survive_fail'], '.3f')}** | 0.5 (chance) | {t['rollouts']} |",
        "| 3 | Open-loop position RMSE / web radius at h = 1, 5, 10, 20, 50 (validation) | "
        + ", ".join(f"{v['rmse_at'][str(h)]:.4f}" for h in HORIZONS) + " | — | " + f"{v['rollouts']} |",
        f"| 4 | Speedup, simulator vs latent rollout per frame | {m['speedup']['speedup']:.0f}x "
        f"({m['speedup']['model_s_per_frame'] * 1e3:.3f} ms vs {m['speedup']['sim_s_per_frame'] * 1e3:.1f} ms) | 1x | 1 rollout |",
        "",
        "Per held-out silk: " + "; ".join(
            f"{s}: MAE {_fmt(x['mae'])} vs baseline {_fmt(x['baseline_mae'])} (n={x['n_ruptured']}), "
            f"AUC {_fmt(x['auc_survive_fail'], '.3f')}" for s, x in m["test_per_silk"].items()) + ".",
        "",
    ]
    if "path" in m.get("material_latent", {}):
        lines += ["![Material latent, PCA](material_latent.png)", ""]
    lines += [
        "**What was measured.** A latent dynamics model (state encoder, separate material encoder, residual "
        "transition; JEPA-style latent prediction with a stop-gradient target) is given only the frame at which "
        "a dropped mass lands on a simulated orb web, plus the silk's four law parameters and the drop, and rolls "
        "forward open-loop. Its countdown head's first zero is the predicted frame of the first thread rupture. "
        "MAE is over rollouts that actually rupture (n given), against a predictor that always answers the "
        "training mean; the survives-or-fails AUC covers every rollout. Number 2 is measured on two silks whose "
        "rollouts were never seen in training. Results hold for this simulator and its bilinear silk law, "
        "which approximates the measured toughness (see `data/silks.json`).",
        "",
        "Fallbacks and findings: " + (", ".join(m["fallbacks"] + m["findings"]) or "none") + ".",
        "",
    ]
    (RESULTS_DIR / "results.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
