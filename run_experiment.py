"""From a protein sequence to a tearing web: the sequence-conditioned world model experiment.

    python run_experiment.py               # curate, embed, train both models, evaluate, write results
    python run_experiment.py --write-only  # redraw figures and findings from saved results and checkpoints

Question: can the latent dynamics world model predict how a web of an unseen species' silk
deforms and tears when the only thing it knows about the silk is a frozen representation of
that silk's major ampullate spidroin sequence (no measured stiffness, strength or strain)?

Two models are trained identically on the same training-species rollouts, stride 10 (one model
step = 10 simulator frames = 5 ms):

  * sequence-conditioned: each silk's own projected ESM-2 sequence embedding;
  * control: the same embeddings shuffled across the training silks, so every silk receives
    another silk's sequence (a fixed derangement). Same inputs, same parameter count; only the
    pairing between sequence and physics is broken.

Both are then evaluated zero-shot on every rollout of one held-out species, which each model
receives with its own (real) sequence embedding.

Reuses the existing pieces in src/: the rollout feature cache and whole-rollout split
(train.py), the batcher and loss (train.py), the WorldModel and its heads (model.py), and the
open-loop metric helpers (evaluate.py). Nothing in src/ or data/ is modified.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from contract import HELDOUT_DIR, RAW_TABLE, RESULTS_DIR, T_FRAMES, WEB_JSON, append_run_log, utc_stamp  # noqa: E402
from evaluate import auc, predicted_first_rupture, rmse_by_horizon, strided_frames  # noqa: E402
from materials import load_silks  # noqa: E402
from model import TTF_CLIP, ModelConfig, WorldModel  # noqa: E402
from train import (  # noqa: E402
    CHECKPOINT_DIR, Batcher, Dataset, Normaliser, TrainConfig, fit_normaliser, load_checkpoint, load_dataset,
    losses, make_splits, val_latent_loss, val_persistence_loss,
)

log = logging.getLogger("sequence_experiment")

# ------------------------------------------------------------------ fixed choices

STRIDE = 10                                  # 5 ms per step; of strides 1, 5 and 10 in the earlier stride comparison, the
                                             # only one meeting all four of its criteria (stride 5 had the lowest
                                             # latent-loss ratio); not tuned here
HELD_OUT_SILK = "silk03"                     # Araneus pinguis: the mid-range silk nearest the property centroid
UNUSED_SILK = "silk07"                       # Micrathena sagittata: the other species never trained on; unused here
PROJECTED_DIM = 8                            # ten training species -> keep the learned projection small
SEEDS = (0, 1, 2)                            # each model trained three times; seed 0 drawn in the comparison figure
WARMUP_MAX_ITERS = 3000                      # single-step training, stops early once val latent loss falls 10x
UNROLL_5_ITERS = 6000
UNROLL_10_ITERS = 4000
EVAL_EVERY = 100
REPORT_FRAMES = (10, 20, 50, 100)            # frames from contact quoted in the findings
ESM_CHECKPOINT = "esm2_t6_8M_UR50D"

OUT_DIR = CHECKPOINT_DIR / "sequence_experiment"     # git-ignored: models and the embedding cache
RESULTS_JSON = RESULTS_DIR / "sequence_experiment.json"
COMPARISON_PNG = RESULTS_DIR / "web_impact_comparison.png"
ERROR_CURVE_PNG = RESULTS_DIR / "rollout_error_curve.png"
FINDINGS_TXT = RESULTS_DIR / "findings.txt"
LAW_PARAMETER_CHECKPOINT = RESULTS_DIR / "extensions" / "checkpoints" / "e5_k10_w96.pt"

# How "beats" is decided; fixed and logged before any result exists.
DECISION_RULE = (
    "the sequence-conditioned model is said to beat the control on a metric only if its mean over the three "
    "seeds is better and every one of its three seeds is better than every control seed; otherwise the two are "
    "called level on that metric. The headline metric is the time-to-first-break error on the held-out species; "
    "position error, strain error and the survives-or-breaks AUC are reported beside it under the same rule.")

# Interpretation, written by hand after reading this run's numbers (the numbers themselves are filled in
# by write_findings from the results; these paragraphs only interpret them).
PHYSICS_PARAGRAPH = (
    "On this test, the spidroin sequence did not carry physics that transferred to a species the model had never "
    "seen. The model given each silk's real sequence is level with the model given deliberately mismatched sequences "
    "on four things: when the first thread breaks, whether one breaks at all, where the nodes go, and how far the "
    "threads stretch. The single exception is position error at 25 ms. With about ten comparisons under the rule, "
    "one such 'win' is roughly what chance alone produces. Neither model beats simply guessing the average break "
    "time on the unseen species.\n"
    "Both models do well on new drops onto the ten silks they trained on. So the sequence input is working as a "
    "label for a silk the model already knows, not as a description of that silk's mechanics. A shuffled label "
    "works about as well.\n"
    "The same architecture given the four measured law parameters, one seed, keeps the whole web tracked until "
    "about 40 ms on this species. Both sequence models lose it between 30 and 40 ms. That is when this silk's "
    "earliest threads start to break, and when the silk's yield and failure behaviour starts to govern the motion. "
    "That is the part the sequence did not supply.\n"
    "This does not show that a spidroin sequence holds no mechanical information. Published sequence-to-property "
    "models report some. What it shows is that ten training species, one sequence each, are too few for a world "
    "model to learn that mapping implicitly through web dynamics. Getting there would need many more simulated "
    "silks, or a sequence-to-property step trained on the whole property table and fed to the model explicitly.")
SURPRISES_PARAGRAPH = (
    "The open-loop rollout breaks down abruptly. Until about 25 ms both sequence models track the unseen web to "
    "within about one percent of its radius, well inside the copy-previous-frame reference. Over the next 10-15 ms "
    "the error grows roughly tenfold. By 50 ms the strain error is worse than holding the first frame still. I "
    "checked what happens on the rollout drawn in the comparison figure. At 20 ms the predicted web sags almost "
    "exactly as the simulated one does. By 40 ms the predicted web has sprung back almost flat, while the landing "
    "node keeps sinking. In both models every thread drawn as gone at 40 ms is attached to the landing node, "
    "stretched past failure by that mismatch. These are artefacts, not a predicted tear pattern.\n"
    "The control has the better survives-or-breaks AUC on two of three seeds. That is not a win under the rule, but "
    "it points the opposite way to the hypothesis.\n"
    "The sequence-conditioned model predicts the first break early, by about 6-8 ms, on every seed. The control's "
    "timing error swings from early to late across seeds. The real sequence made the timing error more consistent, "
    "not smaller. The law-parameter model errs late instead.\n"
    "ESM-2 (fair-esm) ran on the CPU without problems, and the run completed at the first attempt.\n"
    "After the run I fixed four mistakes in the reporting code, all wording, none affecting any computed number:\n"
    "- The per-model log lines labelled frame 50 as '50 ms' when it is 25 ms.\n"
    "- A verdict was missing its verb ('level with' instead of 'is level with').\n"
    "- The convergence summary joined two unrelated claims into one sentence.\n"
    "- The late-training change was reported as 'changed by' when the validation loss had actually risen.\n"
    "The figures and this file were then regenerated from the saved results and checkpoints without retraining.\n"
    "One data limitation: the table has only two complete sequences for the held-out species, and 91 for the ten "
    "training species, of which the model sees ten.")

BLUE, ORANGE, INK, INK2, GRID, NEUTRAL = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#9a9a9a"


def say(sentence: str) -> None:
    """One plain sentence to the run log and the console."""
    log.info(sentence)
    append_run_log(f"- {utc_stamp()} {sentence}")


# --------------------------------------------------------------- sequence curation


def curate_sequences() -> dict:
    """Pick each silk's spidroin sequence, split strictly by species, and count both sides.

    Rows missing stiffness (E), tensile strength or breaking strain are dropped first. A species is
    genus + species epithet; OTU-level names such as "Araneus sp. (OTU0080)" count as their own species.
    """
    import pandas as pd

    raw = pd.read_csv(RAW_TABLE)
    complete = raw.dropna(subset=["E", "strength", "strain", "sequence"]).copy()
    complete["species_key"] = complete["genus"].astype(str) + " " + complete["species"].astype(str)
    silks = {e["id"]: e for e in load_silks()}
    seq, species = {}, {}
    for sid, e in silks.items():
        row = raw.loc[e["source_row"]]
        assert int(row["idv"]) == int(e["idv"]), f"{sid}: source row does not match its idv"
        assert e["source_row"] in complete.index, f"{sid}: its source row is incomplete"
        seq[sid] = str(row["sequence"]).upper()
        species[sid] = f"{row['genus']} {row['species']}"
    train_ids = sorted(s for s, e in silks.items() if not e["heldout"])
    assert HELD_OUT_SILK in silks and silks[HELD_OUT_SILK]["heldout"] and silks[UNUSED_SILK]["heldout"]
    held_species = species[HELD_OUT_SILK]
    train_species = sorted({species[s] for s in train_ids})
    # Strict species grouping: the held-out species appears nowhere on the training side.
    assert held_species not in train_species, "held-out species also appears among training silks"
    assert species[UNUSED_SILK] not in train_species
    assert seq[HELD_OUT_SILK] not in {seq[s] for s in train_ids}, "held-out sequence duplicated in training"
    n_rows = lambda keys: int(complete["species_key"].isin(keys).sum())  # noqa: E731
    return {
        "rows_in_table": int(len(raw)), "rows_complete": int(len(complete)),
        "rows_dropped_incomplete": int(len(raw) - len(complete)),
        "species_in_table": int(complete["species_key"].nunique()),
        "train_ids": train_ids, "train_species": train_species,
        "train_sequences_used": len(train_ids), "train_sequences_available": n_rows(train_species),
        "held_out_silk": HELD_OUT_SILK, "held_out_species": held_species,
        "held_out_sequences_used": 1, "held_out_sequences_available": n_rows([held_species]),
        "unused_silk": UNUSED_SILK, "unused_species": species[UNUSED_SILK],
        "species_of": species, "sequence_length": {s: len(v) for s, v in seq.items()}, "sequences": seq,
    }


def embed_sequences(seqs: dict[str, str]) -> tuple[dict[str, np.ndarray], dict]:
    """Frozen mean-pooled ESM-2 (8M) embedding per silk; falls back to the hand-built features."""
    cache = OUT_DIR / "embeddings.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            info = json.loads(str(z["info"]))
            return {k: z[k] for k in z.files if k != "info"}, info
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import esm

        model, alphabet = getattr(esm.pretrained, ESM_CHECKPOINT)()
        model.eval()
        convert = alphabet.get_batch_converter()
        layer = model.num_layers
        out = {}
        with torch.no_grad():
            for sid, s in sorted(seqs.items()):
                assert len(s) <= 1022, f"{sid}: sequence longer than the ESM-2 context"
                _, _, toks = convert([(sid, s)])
                rep = model(toks, repr_layers=[layer])["representations"][layer][0]
                out[sid] = rep[1:len(s) + 1].mean(dim=0).numpy().astype(np.float64)  # residues only
        info = {"representation": f"ESM-2 {ESM_CHECKPOINT} (fair-esm), frozen, final layer {layer}, "
                                  "mean-pooled over residues", "dim": int(next(iter(out.values())).size),
                "fallback": False}
    except Exception as exc:  # noqa: BLE001 - any ESM failure takes the named fallback
        from extensions import sequence_features

        log.warning("ESM-2 failed (%s); using hand-built sequence features", exc)
        out = {sid: sequence_features(s) for sid, s in seqs.items()}
        info = {"representation": "hand-built features: amino-acid composition, poly-Ala block statistics, "
                                  "glycine-rich motif counts, log length", "dim": int(next(iter(out.values())).size),
                "fallback": True, "esm_error": repr(exc)}
    np.savez(cache, info=json.dumps(info), **out)
    return out, info


def shuffled_assignment(train_ids: list[str], seed: int) -> dict[str, str]:
    """A fixed derangement: every training silk receives a different training silk's sequence."""
    rng = np.random.default_rng(seed)
    while True:
        perm = rng.permutation(len(train_ids))
        if np.all(perm != np.arange(len(train_ids))):
            return {s: train_ids[p] for s, p in zip(train_ids, perm)}


def embeddings_per_rollout(ds: Dataset, emb: dict[str, np.ndarray], mean: np.ndarray, std: np.ndarray,
                           assignment: dict[str, str]) -> np.ndarray:
    """(R, D) standardised embedding for every rollout; `assignment` maps a silk to whose sequence it gets."""
    return np.stack([(emb[assignment.get(s, s)] - mean) / std for s in ds.silk]).astype(np.float32)


# ----------------------------------------------------------------------- models


def build_sequence_model(ds: Dataset, emb_dim: int, seed: int) -> WorldModel:
    """The stage-2 architecture with its material input replaced: a learned linear projection of the
    sequence embedding to PROJECTED_DIM feeds the unchanged material encoder."""
    torch.manual_seed(seed)
    cfg = ModelConfig(state_dim=ds.features.shape[2], n_nodes=ds.n_nodes, n_edges=ds.n_edges, latent=96,
                      material_dim=PROJECTED_DIM, ttf_clip=TTF_CLIP / STRIDE)
    model = WorldModel(cfg)
    model.material_encoder = nn.Sequential(nn.Linear(emb_dim, PROJECTED_DIM), model.material_encoder)
    return model


def _train_steps(model: WorldModel, opt: torch.optim.Optimizer, batcher: Batcher, val: dict, cfg: TrainConfig,
                 unroll: int, max_iters: int, stage: str, history: list, stop_at: float | None = None) -> float:
    n_pos = 3 * batcher.ds.n_nodes
    last = val_latent_loss(model, val, cfg, n_pos)
    for it in range(1, max_iters + 1):
        loss = losses(model, batcher.sample(cfg.batch, unroll), cfg, n_pos)
        opt.zero_grad()
        loss["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if it % EVAL_EVERY == 0:
            last = val_latent_loss(model, val, cfg, n_pos)
            history.append({"stage": stage, "iter": it, "val_latent": last,
                            **{f"train_{k}": float(v.detach()) for k, v in loss.items()}})
            if stop_at is not None and last <= stop_at:
                break
    return last


def train_world_model(label: str, ds: Dataset, norm: Normaliser, splits: dict[str, np.ndarray],
                      emb_rows: np.ndarray, seed: int) -> dict:
    """Same schedule for every model: single-step warm-up (stops once val latent loss falls 10x),
    then fixed iteration counts at 5- and 10-step unrolls. Saves the checkpoint; returns a summary."""
    t0 = time.perf_counter()
    cfg = TrainConfig(seed=seed, stride=STRIDE)
    model = build_sequence_model(ds, emb_rows.shape[1], seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    batcher = Batcher(ds, norm, splits["train"], np.random.default_rng(seed), STRIDE)
    batcher.mat = emb_rows                       # material input := the (projected) sequence embedding
    val_rng = np.random.default_rng(cfg.split_seed + 1)
    val_b = Batcher(ds, norm, splits["val"], val_rng, STRIDE)
    val_b.mat = emb_rows
    val = val_b.windows(splits["val"][val_rng.integers(0, splits["val"].size, cfg.val_windows)],
                        val_rng.integers(0, T_FRAMES - STRIDE, cfg.val_windows), 1)
    n_pos = 3 * ds.n_nodes
    history: list[dict] = []
    init = val_latent_loss(model, val, cfg, n_pos)
    warm = _train_steps(model, opt, batcher, val, cfg, 1, WARMUP_MAX_ITERS, "warmup", history, init / 10.0)
    _train_steps(model, opt, batcher, val, cfg, 5, UNROLL_5_ITERS, "unroll_5", history)
    _train_steps(model, opt, batcher, val, cfg, 10, UNROLL_10_ITERS, "unroll_10", history)
    model.eval()
    end, persist = val_latent_loss(model, val, cfg, n_pos), val_persistence_loss(model, val)
    tail = [h["val_latent"] for h in history if h["stage"] == "unroll_10"]
    k = max(len(tail) // 5, 1)
    summary = {
        "label": label, "seed": seed, "wall_min": (time.perf_counter() - t0) / 60.0,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "warmup_iters": int(max([h["iter"] for h in history if h["stage"] == "warmup"], default=0)),
        "val_latent_init": init, "val_latent_after_warmup": warm, "val_latent_end": end,
        "val_latent_copy_previous": persist, "ratio_to_copy_previous": end / persist,
        # change in val latent loss over the last fifth of the 10-step stage vs the fifth before it
        "late_relative_change": (float(np.mean(tail[-k:])) / float(np.mean(tail[-2 * k:-k])) - 1.0)
        if len(tail) >= 2 * k else None,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "emb_dim": emb_rows.shape[1], "summary": summary,
                "history": history}, OUT_DIR / f"{label}_seed{seed}.pt")
    return summary


def load_sequence_model(ds: Dataset, label: str, seed: int) -> WorldModel:
    ck = torch.load(OUT_DIR / f"{label}_seed{seed}.pt", weights_only=False)
    model = build_sequence_model(ds, ck["emb_dim"], seed)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


# -------------------------------------------------------------------- evaluation


@torch.no_grad()
def open_loop_rollout(model: WorldModel, norm: Normaliser, ds: Dataset, rows: np.ndarray,
                      material: np.ndarray) -> dict[str, np.ndarray]:
    """Encode the contact frame only, roll forward one step per STRIDE frames, read the heads.
    `material` is the (R, D) material input; positions come back as (R, S, N, 3) in metres."""
    steps = strided_frames(STRIDE).size
    x0 = torch.from_numpy(norm.features(np.asarray(ds.features[rows, 0])).astype(np.float32))
    drop = torch.from_numpy(norm.drop(ds.drop[rows]).astype(np.float32))
    z = model.rollout(model.encode(x0), model.material(torch.from_numpy(material)), drop, steps - 1)
    out = model.read(z)
    n3 = 3 * ds.n_nodes
    pos = out["pos"].numpy() * norm.feat_std[:n3] + norm.feat_mean[:n3]
    ttf = out["ttf"].numpy()
    return {"pos": pos.reshape(len(rows), steps, ds.n_nodes, 3), "ttf": ttf,
            "event_prob": torch.sigmoid(out["event_logit"]).numpy(),
            "pred_first_rupture": STRIDE * predicted_first_rupture(ttf)}


def edge_strain(pos: np.ndarray, edges: np.ndarray, rest_length: np.ndarray) -> np.ndarray:
    """(..., N, 3) node positions -> (..., E) engineering strain L / L0 - 1."""
    d = pos[..., edges[:, 1], :] - pos[..., edges[:, 0], :]
    return np.linalg.norm(d, axis=-1) / rest_length - 1.0


def simulator_truth(ds: Dataset, rows: np.ndarray) -> dict[str, np.ndarray]:
    """Simulator positions, strain and rupture masks at the strided frames, read from the rollout files."""
    fr = strided_frames(STRIDE)
    pos, strain, rupt = [], [], []
    for r in rows:
        with np.load(HELDOUT_DIR / ds.files[r]) as z:
            pos.append(z["pos"][fr].astype(np.float64))
            strain.append(z["strain"][fr].astype(np.float64))
            rupt.append(z["ruptured"][fr])
    return {"pos": np.stack(pos), "strain": np.stack(strain), "ruptured": np.stack(rupt),
            "first_rupture": ds.first_rupture[rows]}


def strain_rmse(pred: np.ndarray, true: np.ndarray, ruptured: np.ndarray) -> np.ndarray:
    """(R, S, E) -> (S,) strain RMSE over threads still intact in the simulator at that frame."""
    keep = ~ruptured
    return np.sqrt(((pred - true) ** 2 * keep).sum(axis=(0, 2)) / np.maximum(keep.sum(axis=(0, 2)), 1))


def timing_metrics(true_fr: np.ndarray, pred_fr: np.ndarray, event_prob: np.ndarray, baseline: float,
                   frame_ms: float) -> dict:
    """When: first-break error (ms) over rollouts that break. Whether: countdown reaching zero inside the
    120 recorded frames vs an actual break, plus the survives-or-breaks AUC."""
    m = true_fr >= 0
    err = pred_fr[m] - true_fr[m]
    says_breaks = pred_fr < T_FRAMES
    return {
        "n_rollouts": int(true_fr.size), "n_break": int(m.sum()),
        "first_break_mae_ms": float(np.abs(err).mean() * frame_ms),
        "first_break_signed_ms": float(err.mean() * frame_ms),
        "mean_predictor_mae_ms": float(np.abs(baseline - true_fr[m]).mean() * frame_ms),
        "auc": auc(m, event_prob.max(axis=1)),
        "says_breaks_and_breaks": int((says_breaks & m).sum()), "says_breaks_but_holds": int((says_breaks & ~m).sum()),
        "says_holds_but_breaks": int((~says_breaks & m).sum()), "says_holds_and_holds": int((~says_breaks & ~m).sum()),
    }


def unseen_species_error(pred: dict[str, np.ndarray], truth: dict[str, np.ndarray], web: dict, baseline: float,
                         frame_ms: float) -> dict:
    """Every number the findings quote for one model on the held-out species."""
    edges, rest = np.asarray(web["edges"]), np.asarray(web["rest_length"])
    pos_curve = rmse_by_horizon(pred["pos"], truth["pos"], web["web_radius"])
    s_curve = strain_rmse(edge_strain(pred["pos"], edges, rest), truth["strain"], truth["ruptured"])
    return {"position_rmse_over_radius": pos_curve.tolist(), "strain_rmse": s_curve.tolist(),
            **timing_metrics(truth["first_rupture"], pred["pred_first_rupture"], pred["event_prob"], baseline,
                             frame_ms)}


def reference_curves(truth: dict[str, np.ndarray], radius: float) -> dict[str, list[float]]:
    """Hold the contact frame fixed; copy the true previous strided frame (teacher-forced)."""
    pos, strain, rupt = truth["pos"], truth["strain"], truth["ruptured"]
    hold_p, prev_p = np.repeat(pos[:, :1], pos.shape[1], axis=1), np.concatenate([pos[:, :1], pos[:, :-1]], axis=1)
    hold_s, prev_s = (np.repeat(strain[:, :1], strain.shape[1], axis=1),
                      np.concatenate([strain[:, :1], strain[:, :-1]], axis=1))
    return {"hold_first_frame_position": rmse_by_horizon(hold_p, pos, radius).tolist(),
            "copy_previous_frame_position": rmse_by_horizon(prev_p, pos, radius).tolist(),
            "hold_first_frame_strain": strain_rmse(hold_s, strain, rupt).tolist(),
            "copy_previous_frame_strain": strain_rmse(prev_s, strain, rupt).tolist()}


# ------------------------------------------------------------------------ figures


def _model_panel_rupture(strain: np.ndarray, fail: float) -> np.ndarray:
    """(S, E) predicted strain -> cumulative 'drawn absent' mask: predicted strain has exceeded failure."""
    return np.maximum.accumulate(strain > fail, axis=0)


def draw_web_impact_comparison(res: dict, ds: Dataset, norm: Normaliser, splits: dict, emb_rows: dict,
                               web: dict) -> dict:
    """Simulator vs sequence-conditioned vs control on one held-out rollout, four timepoints."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from render import BG, MUTED, STRAIN_RAMP, TEXT, WIDTH_PT, RenderConfig, projector

    test = splits["test"]
    fr_all = ds.first_rupture[test]
    breaking = np.flatnonzero(fr_all >= 0)
    median = float(np.median(fr_all[breaking]))
    pick = int(breaking[np.argmin(np.abs(fr_all[breaking] - median) + 1e-6 * breaking)])  # rule, not taste
    row = test[pick:pick + 1]
    fr = int(fr_all[pick])
    frames = strided_frames(STRIDE)
    before = max(10, (fr // STRIDE) * STRIDE if fr % STRIDE else fr - STRIDE)
    after = min((fr // STRIDE + 1) * STRIDE, int(frames[-1]))
    times = sorted({10, before, after, int(frames[-1])})
    truth = simulator_truth(ds, row)
    edges, rest = np.asarray(web["edges"]), np.asarray(web["rest_length"])
    mid = np.asarray(web["material_id"])
    fail = float(next(e for e in load_silks() if e["id"] == HELD_OUT_SILK)["failure_strain"])
    rows_spec = [("Simulator", None), ("Sequence-conditioned model", "sequence"),
                 ("Control (shuffled sequences)", "control")]
    panels = []
    for title, label in rows_spec:
        if label is None:
            pos, strain, gone = truth["pos"][0], truth["strain"][0], truth["ruptured"][0]
            note = f"first thread breaks at frame {fr} ({fr * res['frame_ms']:.1f} ms)"
        else:
            model = load_sequence_model(ds, label, 0)
            p = open_loop_rollout(model, norm, ds, row, emb_rows[label][row])
            pos = p["pos"][0]
            strain = edge_strain(pos, edges, rest)
            gone = _model_panel_rupture(strain, fail)
            pf = float(p["pred_first_rupture"][0])
            note = (f"countdown says first break at frame {pf:.0f} ({pf * res['frame_ms']:.1f} ms)"
                    if pf < T_FRAMES else "countdown never reaches zero: says the web holds")
        panels.append((title, note, pos, strain, gone))
    proj = projector(RenderConfig())
    pts = np.concatenate([(p[2][[t // STRIDE for t in times]].reshape(-1, 3)) @ proj.T for p in panels])
    pad = 0.06 * (pts.max(0) - pts.min(0))
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    fig = plt.figure(figsize=(17, 11.2), dpi=200, facecolor=BG)
    gs = fig.add_gridspec(3, len(times), left=0.17, right=0.995, top=0.90, bottom=0.15, wspace=0.02, hspace=0.06)
    landing = int(ds.drop[row[0], 2])
    for i, (title, note, pos, strain, gone) in enumerate(panels):
        for j, t in enumerate(times):
            s = t // STRIDE
            ax = fig.add_subplot(gs[i, j])
            ax.set_facecolor(BG)
            ax.set_axis_off()
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            ax.set_aspect("equal")
            vis = ~gone[s]
            p2 = pos[s] @ proj.T
            seg = np.stack([p2[edges[:, 0]], p2[edges[:, 1]]], axis=1)[vis]
            col = STRAIN_RAMP(np.clip(strain[s] / fail, 0.0, 1.0)[vis])
            ax.add_collection(LineCollection(seg, colors=col, linewidths=[0.9 * WIDTH_PT[int(m)] for m in mid[vis]],
                                             capstyle="round"))
            ax.plot(*p2[landing], "o", ms=4.5, color="#f2f2f2", zorder=5)
            n_gone = int(gone[s].sum())
            ax.text(0.02, 0.02, f"{n_gone} thread{'s' if n_gone != 1 else ''} gone" if n_gone else "all threads intact",
                    transform=ax.transAxes, color=MUTED, fontsize=8.5)
            if i == 0:
                tag = "after first break" if t > fr else "before first break"
                ax.set_title(f"{t * res['frame_ms']:.0f} ms after contact (frame {t})\n{tag}", color=TEXT,
                             fontsize=11, pad=6)
        fig.text(0.008, 0.90 - (i + 0.5) * (0.75 / 3) + 0.012, title.replace(" (", "\n("), color=TEXT, fontsize=12, weight="bold",
                 va="center")
        fig.text(0.008, 0.90 - (i + 0.5) * (0.75 / 3) - 0.030, note.replace(": ", ":\n").replace(" at frame", "\nat frame"), color=MUTED,
                 fontsize=8.8, va="top", wrap=True)
    sp = res["curation"]["held_out_species"]
    fig.suptitle(f"Unseen species: {sp} silk ({HELD_OUT_SILK}). Drop of {ds.drop[row[0], 0] * 1e3:.3f} g from "
                 f"{ds.drop[row[0], 1] * 100:.1f} cm onto node {landing}, rollout {Path(ds.files[row[0]]).stem}",
                 color=TEXT, fontsize=13.5, y=0.975)
    cax = fig.add_axes((0.40, 0.105, 0.34, 0.014))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=STRAIN_RAMP), cax=cax, orientation="horizontal")
    cb.set_label(f"thread strain as a fraction of this silk's failure strain ({fail:.3f}); same scale in every panel",
                 color=TEXT, fontsize=9.5)
    cb.ax.tick_params(colors=TEXT, labelsize=8.5)
    cb.outline.set_edgecolor(MUTED)
    fig.text(0.17, 0.018,
             "Model rows: node positions from the observable head, rolled open-loop from the contact frame in 5 ms "
             "steps (seed-0 models). Strain is computed from predicted positions. The model has no per-thread "
             "break output, so a thread is drawn absent once its predicted strain has exceeded the silk's failure "
             "strain. White dot: landing node.", color=MUTED, fontsize=8.3, wrap=True)
    fig.savefig(COMPARISON_PNG, facecolor=BG)
    plt.close(fig)
    return {"rollout": Path(ds.files[row[0]]).stem, "first_break_frame": fr, "frames": times,
            "rule": "held-out rollout that breaks, with first-break frame closest to the median of breaking rollouts"}


def draw_rollout_error_curve(res: dict) -> None:
    """Position (a) and strain (b) error over time on the held-out species, both models, both references."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ms = np.asarray(res["frames"]) * res["frame_ms"]
    ref = res["reference"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=200)
    specs = [("position_rmse_over_radius", "hold_first_frame_position", "copy_previous_frame_position",
              "Node position error / web radius", "a  Where the nodes are"),
             ("strain_rmse", "hold_first_frame_strain", "copy_previous_frame_strain",
              "Thread strain error (RMSE, intact threads)", "b  How far the threads stretch")]
    for ax, (key, hold, prev, ylab, title) in zip(axes, specs):
        sl = slice(1, None)  # frame 0 is the contact frame itself; references are exactly zero there
        for label, color, name in (("sequence", BLUE, "Sequence-conditioned"), ("control", ORANGE, "Control (shuffled)")):
            runs = np.array([r[key] for r in res["models"][label]["held_out"]])
            ax.fill_between(ms[sl], runs.min(0)[sl], runs.max(0)[sl], color=color, alpha=0.16, linewidth=0)
            ax.plot(ms[sl], runs[0][sl], color=color, lw=2.0, marker="o", ms=4,
                    label=f"{name} (seed 0; band = 3 seeds)")
        ax.plot(ms[sl], np.asarray(ref[hold])[sl], color=NEUTRAL, lw=1.6, ls="--", label="Hold first frame")
        ax.plot(ms[sl], np.asarray(ref[prev])[sl], color=INK2, lw=1.6, ls=":", label="Copy previous frame (true)")
        ax.set_yscale("log")
        ax.set_xlabel("Time after contact (ms)", color=INK)
        ax.set_ylabel(ylab, color=INK)
        ax.set_title(title, loc="left", fontsize=11, color=INK, weight="bold")
        ax.grid(True, which="major", color=GRID, lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(f"Open-loop error on the unseen species ({res['curation']['held_out_species']}, "
                 f"{res['n_held_out_rollouts']} rollouts), 5 ms model steps", fontsize=12, color=INK, y=0.985)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(ERROR_CURVE_PNG)
    plt.close(fig)


# ----------------------------------------------------------------------- findings


def _seed_stats(res: dict, label: str, key: str, step: int | None = None, split: str = "held_out") -> list[float]:
    vals = [r[key] if step is None else r[key][step] for r in res["models"][label][split]]
    return [float("nan") if v is None else float(v) for v in vals]


def verdict(seq: list[float], ctl: list[float], higher_is_better: bool = False) -> str:
    """Apply the pre-stated rule: 'beats', 'is beaten by' or 'level'."""
    s, c = np.asarray(seq), np.asarray(ctl)
    if higher_is_better:
        s, c = -s, -c
    if s.mean() < c.mean() and s.max() < c.min():
        return "beats"
    if c.mean() < s.mean() and c.max() < s.min():
        return "is beaten by"
    return "is level with"


def _fmt3(v: list[float], spec: str) -> str:
    return ", ".join(format(x, spec) for x in v)


def write_findings(res: dict) -> None:
    cur, frames, ms = res["curation"], res["frames"], res["frame_ms"]
    rep = res["representation"]
    ref = res["reference"]
    tr = res["training"]
    steps = {f: frames.index(f) for f in REPORT_FRAMES}
    S = lambda k, st=None, sp="held_out": _seed_stats(res, "sequence", k, st, sp)  # noqa: E731
    C = lambda k, st=None, sp="held_out": _seed_stats(res, "control", k, st, sp)  # noqa: E731
    mean = lambda v: float(np.nanmean(v))  # noqa: E731

    ttf_v = verdict(S("first_break_mae_ms"), C("first_break_mae_ms"))
    auc_v = verdict(S("auc"), C("auc"), higher_is_better=True)
    pos_v = {f: verdict(S("position_rmse_over_radius", steps[f]), C("position_rmse_over_radius", steps[f]))
             for f in REPORT_FRAMES}
    str_v = {f: verdict(S("strain_rmse", steps[f]), C("strain_rmse", steps[f])) for f in REPORT_FRAMES}
    beats_prev = {lab: {f: mean(_seed_stats(res, lab, "position_rmse_over_radius", steps[f]))
                        < ref["copy_previous_frame_position"][steps[f]] for f in REPORT_FRAMES}
                  for lab in ("sequence", "control")}
    seq0 = res["models"]["sequence"]["held_out"][0]
    n_break, n_all = seq0["n_break"], seq0["n_rollouts"]
    base_ms = seq0["mean_predictor_mae_ms"]
    law = res.get("law_parameter_reference")

    if ttf_v == "beats":
        headline = ("On the unseen species the sequence-conditioned model predicts the first thread break more "
                    "accurately than the control, on every seed.")
    elif ttf_v == "is beaten by":
        headline = ("On the unseen species the control, whose sequences were shuffled, predicts the first thread "
                    "break more accurately than the sequence-conditioned model on every seed. The real sequence "
                    "did not help.")
    else:
        headline = ("Null result. On the unseen species the sequence-conditioned model and the control, whose "
                    "sequences were shuffled across silks, are level at predicting when the first thread breaks: "
                    "their seed ranges overlap. Giving the model the right spidroin sequence instead of another "
                    "silk's made no measurable difference.")
    L: list[str] = []
    w = L.append
    w("FROM A PROTEIN SEQUENCE TO A TEARING WEB: FINDINGS")
    w(f"Run finished {res['generated']}. Every number below was computed in this run by run_experiment.py; "
      "the raw values are in results/sequence_experiment.json.")
    w("")
    w("THE SHORT VERSION")
    w("")
    w(headline)
    w(f"Over the three seeds, the sequence-conditioned model's first-break error is {_fmt3(S('first_break_mae_ms'), '.2f')} ms "
      f"(mean {mean(S('first_break_mae_ms')):.2f}). The control's is {_fmt3(C('first_break_mae_ms'), '.2f')} ms "
      f"(mean {mean(C('first_break_mae_ms')):.2f}). Always guessing the average training break time gives "
      f"{base_ms:.2f} ms. Each error is over the {n_break} held-out rollouts that break, out of {n_all}.")
    better_than_avg = [lab for lab in ("sequence", "control") if mean(_seed_stats(res, lab, "first_break_mae_ms")) < base_ms]
    w("Measured against that guess-the-average baseline: "
      + ("neither model beats it on average." if not better_than_avg else
         ("both models beat it on average." if len(better_than_avg) == 2 else
          f"only the {'sequence-conditioned model' if better_than_avg[0] == 'sequence' else 'control'} beats it on average.")))
    w("")
    w("WHAT WAS HELD OUT, AND HOW MUCH DATA IS ON EACH SIDE")
    w("")
    w(f"The property table has {cur['rows_in_table']} rows. {cur['rows_dropped_incomplete']} were dropped for a "
      f"missing stiffness, strength, breaking strain or sequence, which leaves {cur['rows_complete']} rows from "
      f"{cur['species_in_table']} species. The simulator's 12 silks are 12 distinct species. Each silk uses the "
      "one spidroin sequence of the table row its measured properties came from.")
    w(f"The held-out species is {cur['held_out_species']} ({cur['held_out_silk']}). It was chosen because it is the "
      "mid-range silk closest to the centre of the property space. That makes it the zero-shot case most inside "
      "the training range, so it gives the sequence its best chance. Everything from this species is test data. "
      f"The table holds {cur['held_out_sequences_available']} complete sequences for it, and the model reads the "
      "one paired with the silk's measured properties.")
    w(f"The training side is {len(cur['train_species'])} species, one silk and one sequence each: "
      f"{', '.join(cur['train_species'])}. The table holds {cur['train_sequences_available']} complete sequences "
      "for these species, but only the 10 paired with the simulated silks are used. No species appears on both "
      "sides, and the held-out sequence matches no training sequence.")
    w(f"The second species that never appears in the rollout training data, {cur['unused_species']} "
      f"({cur['unused_silk']}), is used on neither side here.")
    w(f"Rollouts: {res['n_train_rollouts']} for training and {res['n_val_rollouts']} for validation (unseen "
      f"drops on the training species), the same whole-rollout split used throughout the project. The zero-shot "
      f"test uses all {res['n_held_out_rollouts']} rollouts of {cur['held_out_species']}: 8 landing nodes by 6 "
      f"drop cases, {n_break} of which break a thread within the 60 ms recorded.")
    w("")
    w("HOW THE SEQUENCE IS REPRESENTED")
    w("")
    if rep["fallback"]:
        w(f"ESM-2 could not be used ({rep.get('esm_error')}), so the hand-built sequence features were used "
          f"instead: {rep['representation']}, {rep['dim']} numbers per sequence.")
    else:
        w(f"Representation: {rep['representation']}, giving {rep['dim']} numbers per sequence. It is the smallest "
          "ESM-2 checkpoint and loads and runs on this laptop's CPU in seconds. Nothing in it is fine-tuned. Each "
          "embedding dimension is standardised using the ten training silks.")
    w(f"Before the embedding reaches the model, a learned linear layer projects it to {PROJECTED_DIM} dimensions. "
      f"That output feeds the unchanged material encoder ({PROJECTED_DIM} -> 32 -> 16) that previously read the "
      f"four law parameters. {PROJECTED_DIM} was chosen over 16 because there are only ten training species. Even "
      "8 dimensions are enough to tell ten points apart, though, so the projection does not stop the model "
      "memorising one code per silk. That is exactly why the control matters.")
    w(f"The control is the shuffled one. Each training silk is given another training silk's embedding, through "
      f"a fixed derangement ({', '.join(f'{a}<-{b}' for a, b in res['shuffle'].items())}). The inputs keep the "
      f"same values and the same spread. The control can still tell the ten silks apart and memorise each one; it "
      f"just cannot learn a sequence-to-physics mapping that is true. At test time both models receive the held-out "
      f"species' real embedding. Shuffling was chosen over zeroing because zeroing would remove the per-silk "
      f"identity as well. A sequence model beating a zeroed control would then show only that some per-silk input "
      f"helps, not that the sequence carries physics.")
    w(f"Both models have {tr[0]['parameters']:,} parameters.")
    w("")
    w("DID TRAINING CONVERGE, AND HOW LONG DID IT TAKE")
    w("")
    w(f"Every model followed the same schedule at a stride of {STRIDE} frames (5 ms per step). It began with "
      f"single-step training, which stops once the validation latent loss has fallen tenfold (capped at "
      f"{WARMUP_MAX_ITERS} iterations). Then came {UNROLL_5_ITERS} iterations unrolling 5 steps, then "
      f"{UNROLL_10_ITERS} unrolling 10 steps, at batch 128, learning rate 1e-3 and AdamW.")
    for t in tr:
        lrc = t["late_relative_change"]
        w(f"  {t['label']} seed {t['seed']}: {t['wall_min']:.1f} min. Single-step training ran {t['warmup_iters']} "
          f"iterations. Validation latent loss went from {t['val_latent_init']:.3f} at initialisation to "
          f"{t['val_latent_end']:.4f} at the end, which is {t['ratio_to_copy_previous']:.3f} times the loss of "
          f"simply copying the previous latent. Over the last fifth of training it "
          f"{'rose' if lrc > 0 else 'fell'} by {100 * abs(lrc):.1f}%." if lrc is not None else "")
    total = sum(t["wall_min"] for t in tr)
    flat = all(t["late_relative_change"] is not None and abs(t["late_relative_change"]) < 0.10 for t in tr)
    below = all(t["ratio_to_copy_previous"] < 1.0 for t in tr)
    rose = sum(1 for t in tr if t["late_relative_change"] is not None and t["late_relative_change"] > 0)
    w(f"All six models trained in {total:.0f} min in total, roughly {total / len(tr):.0f} min each. "
      + ("Every run finished below the copy-previous-latent loss, so the transition learned dynamics rather than "
         "persistence. " if below else "At least one run did not get below the copy-previous-latent loss. ")
      + ("Every run had levelled off by the end, changing by less than 10% over the last fifth. " if flat else
         "Not every run had levelled off: some moved by 10% or more over the last fifth. ")
      + f"In {rose} of {len(tr)} runs the single-step validation loss rose during the 10-step unroll training. "
        "That loss is not what the 10-step training optimises, so this is not divergence. It does mean the runs "
        "are converged in schedule, not tuned to a minimum.")
    w("")
    w("THE COMPARISON ON THE UNSEEN SPECIES")
    w("")
    w("This is judged by a rule fixed and logged before any result existed. The sequence-conditioned model "
      "'beats' the control on a metric only if its three-seed mean is better and every one of its seeds is better "
      "than every control seed. Otherwise the two are 'level'.")
    w("")
    w(f"When the first thread breaks. The sequence-conditioned model {ttf_v} the control on this. The error is in "
      f"ms over the {n_break} breaking rollouts, per seed: sequence {_fmt3(S('first_break_mae_ms'), '.2f')}; "
      f"control {_fmt3(C('first_break_mae_ms'), '.2f')}; guess-the-average {base_ms:.2f}. Signed mean error "
      f"(positive means predicted late): sequence {_fmt3(S('first_break_signed_ms'), '+.2f')}; control "
      f"{_fmt3(C('first_break_signed_ms'), '+.2f')}.")
    w(f"Whether a thread breaks at all. The sequence-conditioned model {auc_v} the control on this. The "
      f"survives-or-breaks AUC over all {n_all} rollouts, where 0.5 is chance: sequence "
      f"{_fmt3(S('auc'), '.3f')}; control {_fmt3(C('auc'), '.3f')}. For the seed-0 models, the countdown reaching "
      f"zero inside the recording was read as a yes/no verdict:")
    for lab, name in (("sequence", "sequence-conditioned"), ("control", "control")):
        r0 = res["models"][lab]["held_out"][0]
        w(f"  {name}: of the {r0['n_break']} rollouts that break, it calls {r0['says_breaks_and_breaks']} and misses "
          f"{r0['says_holds_but_breaks']}. Of the {r0['n_rollouts'] - r0['n_break']} that hold, it wrongly calls a "
          f"break on {r0['says_breaks_but_holds']}.")
    w("")
    w("Where the nodes are. This is open-loop node position error as a fraction of the web radius, from the "
      "contact frame onward. Seed values are given at each time, with the two reference lines beside them:")
    for f in REPORT_FRAMES:
        st = steps[f]
        w(f"  {f * ms:.0f} ms: sequence {_fmt3(S('position_rmse_over_radius', st), '.4f')} ({pos_v[f]} the "
          f"control); control {_fmt3(C('position_rmse_over_radius', st), '.4f')}. Holding the first frame gives "
          f"{ref['hold_first_frame_position'][st]:.4f}; copying the true previous frame gives "
          f"{ref['copy_previous_frame_position'][st]:.4f}.")
    for lab, name in (("sequence", "sequence-conditioned model"), ("control", "control")):
        lost = [f for f in REPORT_FRAMES if not beats_prev[lab][f]]
        w(f"The {name} " + ("beats copy-previous-frame at every one of these times." if not lost else
                            f"does NOT beat copy-previous-frame at {', '.join(f'{f * ms:.0f}' for f in lost)} ms.")
          + " (On a three-seed mean. Copy-previous is handed the true previous frame, so it is a demanding reference "
            "for an open-loop model.)")
    w("")
    w("How far the threads stretch. The model has no strain output, so strain is computed from its predicted node "
      "positions and compared with the simulator's strain on threads still intact at that moment. The error is RMSE "
      "in strain units:")
    for f in REPORT_FRAMES:
        st = steps[f]
        w(f"  {f * ms:.0f} ms: sequence {_fmt3(S('strain_rmse', st), '.4f')} ({str_v[f]} the control); control "
          f"{_fmt3(C('strain_rmse', st), '.4f')}. Holding the first frame gives "
          f"{ref['hold_first_frame_strain'][st]:.4f}; copying the true previous frame gives "
          f"{ref['copy_previous_frame_strain'][st]:.4f}.")
    w("")
    w("For context, on the training species. On validation rollouts (unseen drops on silks the models trained on), "
      f"the first-break error over {res['models']['sequence']['val'][0]['n_break']} breaking rollouts is: sequence "
      f"{_fmt3(S('first_break_mae_ms', None, 'val'), '.2f')} ms; control "
      f"{_fmt3(C('first_break_mae_ms', None, 'val'), '.2f')} ms; guess-the-average "
      f"{res['models']['sequence']['val'][0]['mean_predictor_mae_ms']:.2f} ms.")
    if law:
        w(f"A reference from earlier work. The same architecture given the four measured law parameters instead of "
          f"a sequence (the stride-10 checkpoint from the earlier stride experiment, trained on the identical split, "
          f"one seed) gets {law['first_break_mae_ms']:.2f} ms first-break error (signed {law['first_break_signed_ms']:+.2f}) "
          f"and AUC {law['auc']:.3f} on these same {law['n_rollouts']} rollouts. Its position error is "
          f"{law['position_rmse_over_radius'][steps[50]]:.4f} at 25 ms and {law['position_rmse_over_radius'][steps[100]]:.4f} "
          f"at 50 ms, and its strain error is {law['strain_rmse'][steps[100]]:.4f} at 50 ms. That model was evaluated here "
          "but not retrained, and it is one seed, so its numbers are context, not part of the comparison.")
        seq_m = np.mean([h["position_rmse_over_radius"] for h in res["models"]["sequence"]["held_out"]], axis=0)
        ctl_m = np.mean([h["position_rmse_over_radius"] for h in res["models"]["control"]["held_out"]], axis=0)
        w("The whole trajectory. Position error every 5 ms, as a fraction of web radius. The sequence and control "
          "figures are three-seed means; the law-parameter model is one seed:")
        w("  " + "; ".join(f"{f * ms:.0f} ms: {a:.4f} / {b:.4f} / {c:.4f}"
                           for f, a, b, c in zip(frames[1:], seq_m[1:], ctl_m[1:], law["position_rmse_over_radius"][1:]))
          + " (sequence / control / law parameters).")
        brk = np.asarray([f for f in res.get("held_out_first_break_frames", []) if f >= 0])
        if brk.size:
            w(f"On this species the earliest first break is at {brk.min() * ms:.1f} ms and the median at "
              f"{np.median(brk) * ms:.1f} ms.")
    w("")
    w("WHAT THIS SAYS PHYSICALLY")
    w("")
    w(PHYSICS_PARAGRAPH)
    w("")
    w("WHAT SURPRISED ME, AND WHAT I HAD TO WORK AROUND")
    w("")
    w(SURPRISES_PARAGRAPH)
    w("")
    w("CAVEATS THAT TRAVEL WITH THESE NUMBERS")
    w("")
    w("One held-out species, 48 rollouts, three seeds per model. The simulator gives the radial and spiral threads "
      "the same silk and uses a bilinear tension-only law fitted to four measured numbers. The sequence therefore "
      "has, at most, four numbers' worth of physics to recover. The figures show seed 0; the bands on the error "
      "curve show the range over three seeds. The property table is Silkome MaSp (lamm-mit/silkome-masp), licensed "
      "CC BY-NC 4.0.")
    FINDINGS_TXT.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------- main


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-only", action="store_true", help="redraw figures and findings from saved results")
    args = ap.parse_args()
    torch.set_num_threads(4)
    t_start = time.perf_counter()
    ds = load_dataset()
    web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    frame_ms = 1000.0 * float(json.loads((ROOT / "data" / "calibration.json").read_text(encoding="utf-8"))["sim"]["frame_dt"])
    # Same whole-rollout split as every earlier run: both never-trained species out of train/val.
    splits = make_splits(ds, (HELD_OUT_SILK, UNUSED_SILK), TrainConfig().split_seed, TrainConfig().val_fraction)
    splits["test"] = np.flatnonzero(ds.silk == HELD_OUT_SILK)
    assert not set(ds.silk[splits["train"]]) & {HELD_OUT_SILK, UNUSED_SILK}
    norm = fit_normaliser(ds, splits["train"])
    cur = curate_sequences()
    emb, rep = embed_sequences(cur["sequences"])
    train_mat = np.stack([emb[s] for s in cur["train_ids"]])
    e_mean, e_std = train_mat.mean(axis=0), np.maximum(train_mat.std(axis=0), 1e-3)
    shuffle = shuffled_assignment(cur["train_ids"], 0)
    emb_rows = {"sequence": embeddings_per_rollout(ds, emb, e_mean, e_std, {}),
                "control": embeddings_per_rollout(ds, emb, e_mean, e_std, shuffle)}
    # The held-out species receives its own real embedding in both models.
    assert np.array_equal(emb_rows["sequence"][splits["test"]], emb_rows["control"][splits["test"]])

    if args.write_only:
        res = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    else:
        say(f"Sequence experiment started. The held-out species is {cur['held_out_species']} ({HELD_OUT_SILK}). "
            f"Training uses the {len(cur['train_species'])} other species with rollouts ({len(cur['train_ids'])} "
            f"sequences, one per silk); {cur['unused_species']} ({UNUSED_SILK}) is used on neither side. That gives "
            f"{splits['train'].size} training, {splits['val'].size} validation and {splits['test'].size} zero-shot "
            f"test rollouts. Of the property table's {cur['rows_in_table']} rows, {cur['rows_dropped_incomplete']} "
            f"were dropped as incomplete, leaving {cur['rows_complete']} rows from {cur['species_in_table']} species.")
        say(f"The sequence representation is {rep['representation']} ({rep['dim']} numbers per sequence), "
            f"projected to {PROJECTED_DIM} dimensions by a learned linear layer. The control shuffles the "
            f"embeddings across the training silks with a fixed derangement. Stride {STRIDE}; seeds {list(SEEDS)}.")
        say(f"Decision rule, fixed before any result: {DECISION_RULE}")
        truth = simulator_truth(ds, splits["test"])
        tr_fr = ds.first_rupture[splits["train"]]
        baseline = float(tr_fr[tr_fr >= 0].mean())
        res = {"generated": None, "frames": strided_frames(STRIDE).tolist(), "frame_ms": frame_ms,
               "curation": {k: v for k, v in cur.items() if k != "sequences"}, "representation": rep,
               "projected_dim": PROJECTED_DIM, "shuffle": shuffle, "decision_rule": DECISION_RULE,
               "n_train_rollouts": int(splits["train"].size), "n_val_rollouts": int(splits["val"].size),
               "n_held_out_rollouts": int(splits["test"].size), "mean_training_first_break_frame": baseline,
               "reference": reference_curves(truth, web["web_radius"]), "training": [],
               "models": {"sequence": {"held_out": [], "val": []}, "control": {"held_out": [], "val": []}}}
        val_truth_rows = splits["val"]
        for seed in SEEDS:
            for label in ("sequence", "control"):
                summary = train_world_model(label, ds, norm, splits, emb_rows[label], seed)
                res["training"].append(summary)
                model = load_sequence_model(ds, label, seed)
                pred = open_loop_rollout(model, norm, ds, splits["test"], emb_rows[label][splits["test"]])
                held = unseen_species_error(pred, truth, web, baseline, frame_ms)
                vp = open_loop_rollout(model, norm, ds, val_truth_rows, emb_rows[label][val_truth_rows])
                val = timing_metrics(ds.first_rupture[val_truth_rows], vp["pred_first_rupture"], vp["event_prob"],
                                     baseline, frame_ms)
                res["models"][label]["held_out"].append(held)
                res["models"][label]["val"].append(val)
                say(f"Trained the {label} model with seed {seed} in {summary['wall_min']:.1f} min; validation latent "
                    f"loss ended at {summary['ratio_to_copy_previous']:.3f} of copy-previous. On the unseen species "
                    f"its first-break error is {held['first_break_mae_ms']:.2f} ms over {held['n_break']} breaking "
                    f"rollouts (guess-the-average {held['mean_predictor_mae_ms']:.2f} ms), its AUC is "
                    f"{held['auc']:.3f} over {held['n_rollouts']}, and its position error at 25 ms (frame 50) is "
                    f"{held['position_rmse_over_radius'][5]:.4f} of the web radius.")
                RESULTS_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8", newline="\n")
        if LAW_PARAMETER_CHECKPOINT.exists():
            from evaluate import open_loop
            lm, lnorm, lck = load_checkpoint(LAW_PARAMETER_CHECKPOINT)
            assert lck["splits"]["train"] == splits["train"].tolist(), "law-parameter checkpoint split differs"
            lp = open_loop(lm, lnorm, ds, splits["test"], STRIDE)
            lp["pred_first_rupture"] = STRIDE * predicted_first_rupture(lp["ttf"])
            res["law_parameter_reference"] = unseen_species_error(lp, truth, web, baseline, frame_ms)
        res["generated"] = utc_stamp()
        res["wall_min"] = (time.perf_counter() - t_start) / 60.0
    res["held_out_first_break_frames"] = ds.first_rupture[splits["test"]].tolist()
    res["comparison_figure"] = draw_web_impact_comparison(res, ds, norm, splits, emb_rows, web)
    draw_rollout_error_curve(res)
    RESULTS_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8", newline="\n")
    write_findings(res)
    if not args.write_only:
        say(f"Sequence experiment finished in {res['wall_min']:.0f} min; wrote results/web_impact_comparison.png, "
            "results/rollout_error_curve.png and results/findings.txt.")


if __name__ == "__main__":
    main()
