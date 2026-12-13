"""Stage 2 training: JEPA-style latent dynamics on the stage-1 rollouts.

    python src/train.py            # trains, writes checkpoints/model.pt, logs gate 1

Data are read lazily: every rollout's per-frame features are written once to a float32
memmap under checkpoints/cache/ (git-ignored, regenerable from data/rollouts), and
batches are gathered from it. Features per frame: pos (N*3), vel (N*3) and strain (E)
with ruptured edges' strain set to 0 (a ruptured edge's geometric strain is node
separation, not thread strain; see contract.py).

Latent loss: transition prediction against the encoder applied to the true next frame,
with stop-gradient on the target (JEPA). It is reported normalised by the target's
per-dimension variance, so shrinking the latent cannot fake a falling loss. The heads
(time-to-failure, observable) are trained on encoded and on predicted latents, and
their gradients reach the encoder; this anchors the latent against collapse.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from contract import (
    HELDOUT_DIR, ROOT, SEED, T_FRAMES, TRAIN_DIR, WEB_JSON, append_run_log, parse_rollout_filename,
    utc_stamp,
)
from materials import load_silks
from model import TTF_CLIP, ModelConfig, WorldModel

log = logging.getLogger("train")

CHECKPOINT_DIR: Path = ROOT / "checkpoints"
CACHE_DIR: Path = CHECKPOINT_DIR / "cache"


@dataclass(frozen=True)
class TrainConfig:
    """Stage-2 knobs, constructed once and passed down."""

    seed: int = SEED                  # model init and batch sampling
    split_seed: int = SEED            # rollout split; fixed across seed replicates
    val_fraction: float = 0.2
    batch: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    latent: int = 96
    phase_minutes: tuple[float, float, float] = (15.0, 5.0, 5.0)  # caps: single-step, unroll 5, unroll 10
    phase_unroll: tuple[int, int, int] = (1, 5, 10)
    phase1_target_drop: float = 10.0  # stop phase 1 once val latent loss fell this much
    eval_every: int = 100
    val_windows: int = 1024
    w_ttf: float = 1.0
    w_event: float = 0.5
    w_obs: float = 1.0
    zero_material: bool = False
    heldout_ids: tuple[str, ...] | None = None   # None: the silks.json holdout
    out_path: Path = CHECKPOINT_DIR / "model.pt"
    log_gates: bool = True                       # stage 2 run logs gates; stage 4 runs do not
    threads: int = 4
    stride: int = 1   # stage 4, E5: one model step = `stride` simulator frames; 1 = stage 2


# ------------------------------------------------------------------- data


@dataclass(frozen=True)
class Dataset:
    """Index of all rollouts plus the memmapped per-frame features."""

    files: tuple[str, ...]
    silk: np.ndarray          # (R,) str
    case: np.ndarray          # (R,) int
    node: np.ndarray          # (R,) int
    material: np.ndarray      # (R, 4) raw law parameters
    drop: np.ndarray          # (R, 3) raw [mass, height, landing node]
    first_rupture: np.ndarray # (R,) int, -1 if none
    features: np.ndarray      # memmap (R, T, F) float32
    n_nodes: int
    n_edges: int


def _rollout_files() -> list[Path]:
    return sorted(TRAIN_DIR.glob("*.npz")) + sorted(HELDOUT_DIR.glob("*.npz"))


def _files_digest(files: list[Path]) -> str:
    h = hashlib.sha256()
    for f in files:
        st = f.stat()
        h.update(f"{f.name}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


def load_dataset() -> Dataset:
    """Build (once) and open the feature memmap for every rollout on disk."""
    files = _rollout_files()
    web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    n, e = web["n_nodes"], web["n_edges"]
    n_feat = 6 * n + e
    digest = _files_digest(files)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    feat_path = CACHE_DIR / f"features_{digest}.npy"
    meta_path = CACHE_DIR / f"meta_{digest}.npz"
    if not (feat_path.exists() and meta_path.exists()):
        log.info("building feature cache %s for %d rollouts", feat_path.name, len(files))
        tmp = feat_path.with_suffix(".tmp.npy")
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(files), T_FRAMES, n_feat))
        mats, drops, frs = [], [], []
        for i, f in enumerate(files):
            with np.load(f) as z:
                strain = np.where(z["ruptured"], 0.0, z["strain"]).astype(np.float32)
                mm[i] = np.concatenate([z["pos"].reshape(T_FRAMES, -1), z["vel"].reshape(T_FRAMES, -1),
                                        strain], axis=1)
                mats.append(z["material"])
                drops.append(z["drop"])
                frs.append(int(z["first_rupture"]))
        mm.flush()
        del mm
        tmp.replace(feat_path)
        np.savez(meta_path, files=np.array([f.name for f in files]), material=np.array(mats),
                 drop=np.array(drops), first_rupture=np.array(frs))
    meta = np.load(meta_path)
    names = [str(s) for s in meta["files"]]
    parsed = [parse_rollout_filename(s) for s in names]
    return Dataset(
        files=tuple(names),
        silk=np.array([p[0] for p in parsed]),
        node=np.array([p[1] for p in parsed]),
        case=np.array([p[2] for p in parsed]),
        material=meta["material"].astype(np.float64),
        drop=meta["drop"].astype(np.float64),
        first_rupture=meta["first_rupture"].astype(np.int64),
        features=np.load(feat_path, mmap_mode="r"),
        n_nodes=n, n_edges=e,
    )


def make_splits(ds: Dataset, heldout_ids: tuple[str, ...], split_seed: int,
                val_fraction: float) -> dict[str, np.ndarray]:
    """Whole-rollout splits: per training silk, a seeded 20% to validation; all rollouts of
    held-out silks to test. Asserts no rollout appears in two splits."""
    rng = np.random.default_rng(split_seed)
    train, val = [], []
    for sid in sorted(set(ds.silk.tolist()) - set(heldout_ids)):
        idx = np.flatnonzero(ds.silk == sid)
        idx = idx[rng.permutation(idx.size)]
        n_val = int(round(val_fraction * idx.size))
        val.extend(idx[:n_val].tolist())
        train.extend(idx[n_val:].tolist())
    test = np.flatnonzero(np.isin(ds.silk, list(heldout_ids))).tolist()
    splits = {"train": np.array(sorted(train)), "val": np.array(sorted(val)), "test": np.array(sorted(test))}
    sets = {k: set(v.tolist()) for k, v in splits.items()}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    files = {k: {ds.files[i] for i in v} for k, v in splits.items()}
    assert not (files["train"] & files["val"]) and not (files["train"] & files["test"]) and not (files["val"] & files["test"])
    assert sum(len(v) for v in sets.values()) == len(ds.files)
    return splits


@dataclass(frozen=True)
class Normaliser:
    """Feature, material and drop normalisation, fitted on the training split only."""

    feat_mean: np.ndarray
    feat_std: np.ndarray
    mat_mean: np.ndarray
    mat_std: np.ndarray
    drop_mean: np.ndarray     # over [mass, height]
    drop_std: np.ndarray
    node_xy: np.ndarray       # (N, 2) rest position / web radius, for the landing node

    def features(self, x: np.ndarray) -> np.ndarray:
        return (x - self.feat_mean) / self.feat_std

    def material(self, m: np.ndarray) -> np.ndarray:
        return (m - self.mat_mean) / self.mat_std

    def drop(self, d: np.ndarray) -> np.ndarray:
        md = (d[..., :2] - self.drop_mean) / self.drop_std
        xy = self.node_xy[d[..., 2].astype(np.int64)]
        return np.concatenate([md, xy], axis=-1)

    def as_dict(self) -> dict[str, list]:
        return {k: v.tolist() for k, v in asdict(self).items()}

    @staticmethod
    def from_dict(d: dict) -> "Normaliser":
        return Normaliser(**{k: np.asarray(v) for k, v in d.items()})


def fit_normaliser(ds: Dataset, train_idx: np.ndarray) -> Normaliser:
    n_feat = ds.features.shape[2]
    s1, s2, count = np.zeros(n_feat), np.zeros(n_feat), 0
    for i in train_idx:  # streamed, one rollout at a time
        x = np.asarray(ds.features[i], dtype=np.float64)
        s1 += x.sum(axis=0)
        s2 += (x**2).sum(axis=0)
        count += x.shape[0]
    mean = s1 / count
    std = np.sqrt(np.maximum(s2 / count - mean**2, 0.0))
    n3 = 3 * ds.n_nodes
    floor = np.concatenate([np.full(n3, 1e-3), np.full(n3, 1e-2), np.full(ds.n_edges, 1e-3)])
    std = np.maximum(std, floor)
    web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    rest = np.asarray(web["rest_pos"])[:, :2] / web["web_radius"]
    mats = ds.material[train_idx]
    drops = ds.drop[train_idx, :2]
    return Normaliser(
        feat_mean=mean.astype(np.float32), feat_std=std.astype(np.float32),
        mat_mean=mats.mean(axis=0), mat_std=np.maximum(mats.std(axis=0), 1e-6),
        drop_mean=drops.mean(axis=0), drop_std=np.maximum(drops.std(axis=0), 1e-9),
        node_xy=rest,
    )


def ttf_targets(first_rupture: np.ndarray, frames: np.ndarray, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Countdown and event targets at frames (B, K) for rollouts with first_rupture (B,).

    ttf = clip(first_rupture - t, 0, 60) / stride for rupturing rollouts (0 once ruptured),
    60 / stride if the rollout never ruptures, i.e. the countdown is in model steps; event =
    1 if a rupture has happened or happens within 60 frames of t (a physical horizon, the
    same for every stride).
    """
    fr = first_rupture[:, None]
    gap = fr - frames
    rupt = fr >= 0
    ttf = np.where(rupt, np.clip(gap, 0, TTF_CLIP), TTF_CLIP) / stride
    event = rupt & (gap <= TTF_CLIP)
    return ttf.astype(np.float32), event.astype(np.float32)


class Batcher:
    """Random windows of K+1 frames, `stride` frames apart, from a split, gathered from the memmap."""

    def __init__(self, ds: Dataset, norm: Normaliser, idx: np.ndarray, rng: np.random.Generator,
                 stride: int = 1) -> None:
        self.ds, self.norm, self.idx, self.rng, self.stride = ds, norm, idx, rng, stride
        self.mat = norm.material(ds.material).astype(np.float32)
        self.drop = norm.drop(ds.drop).astype(np.float32)

    def windows(self, rows: np.ndarray, starts: np.ndarray, k: int) -> dict[str, torch.Tensor]:
        st = self.stride
        x = np.stack([self.ds.features[r, s:s + k * st + 1:st] for r, s in zip(rows, starts)])
        frames = starts[:, None] + st * np.arange(k + 1)[None, :]
        ttf, event = ttf_targets(self.ds.first_rupture[rows], frames, st)
        xn = self.norm.features(x).astype(np.float32)
        return {
            "x": torch.from_numpy(xn),
            "mat": torch.from_numpy(self.mat[rows]),
            "drop": torch.from_numpy(self.drop[rows]),
            "ttf": torch.from_numpy(ttf),
            "event": torch.from_numpy(event),
        }

    def sample(self, batch: int, k: int) -> dict[str, torch.Tensor]:
        rows = self.idx[self.rng.integers(0, self.idx.size, batch)]
        starts = self.rng.integers(0, T_FRAMES - k * self.stride, batch)
        return self.windows(rows, starts, k)


# --------------------------------------------------------------- training


def losses(model: WorldModel, b: dict[str, torch.Tensor], cfg: TrainConfig, n_pos: int) -> dict[str, torch.Tensor]:
    x = b["x"]                                   # (B, K+1, F)
    k = x.shape[1] - 1
    z = model.encode(x)                          # (B, K+1, L)
    target = z[:, 1:].detach()                   # stop-gradient target (JEPA)
    m = model.material(b["mat"])
    zr = model.rollout(z[:, 0], m, b["drop"], k)[:, 1:]   # (B, K, L) predicted
    var = target.reshape(-1, target.shape[-1]).var(dim=0).mean() + 1e-8
    latent = F.mse_loss(zr, target) / var
    zall = torch.cat([z, zr], dim=1)
    out = model.read(zall)
    ttf_t = torch.cat([b["ttf"], b["ttf"][:, 1:]], dim=1)
    ev_t = torch.cat([b["event"], b["event"][:, 1:]], dim=1)
    pos_t = torch.cat([x[..., :n_pos], x[:, 1:, :n_pos]], dim=1)
    res = {"latent": latent}
    if "ttf" in out:
        clip = model.cfg.ttf_clip
        res["ttf"] = F.smooth_l1_loss(out["ttf"] / clip, ttf_t / clip)
        res["event"] = F.binary_cross_entropy_with_logits(out["event_logit"], ev_t)
    if "pos" in out:
        res["obs"] = F.mse_loss(out["pos"], pos_t)
    res["total"] = (latent + cfg.w_ttf * res.get("ttf", 0.0) + cfg.w_event * res.get("event", 0.0)
                    + cfg.w_obs * res.get("obs", 0.0))
    return res


@torch.no_grad()
def val_latent_loss(model: WorldModel, val: dict[str, torch.Tensor], cfg: TrainConfig, n_pos: int) -> float:
    model.eval()
    out = losses(model, val, cfg, n_pos)["latent"].item()
    model.train()
    return out


@torch.no_grad()
def val_persistence_loss(model: WorldModel, val: dict[str, torch.Tensor]) -> float:
    """Normalised latent loss of predicting z_t+1 = z_t (no dynamics), same windows."""
    z = model.encode(val["x"])
    target = z[:, 1]
    var = target.var(dim=0).mean() + 1e-8
    return float(F.mse_loss(z[:, 0], target) / var)


@dataclass
class TrainResult:
    config: TrainConfig
    model: WorldModel
    norm: Normaliser
    splits: dict[str, np.ndarray]
    history: list[dict] = field(default_factory=list)
    gate1: dict = field(default_factory=dict)
    wall_s: float = 0.0
    final: dict = field(default_factory=dict)


def _phase(model: WorldModel, opt: torch.optim.Optimizer, batcher: Batcher, val: dict, cfg: TrainConfig,
           k: int, minutes: float, n_pos: int, history: list, phase: int,
           stop_at: float | None = None) -> float:
    t0 = time.perf_counter()
    it = 0
    last = val_latent_loss(model, val, cfg, n_pos)
    while time.perf_counter() - t0 < 60.0 * minutes:
        b = batcher.sample(cfg.batch, k)
        loss = losses(model, b, cfg, n_pos)
        opt.zero_grad()
        loss["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        it += 1
        if it % cfg.eval_every == 0:
            last = val_latent_loss(model, val, cfg, n_pos)
            history.append({"phase": phase, "unroll": k, "iter": it, "t": time.perf_counter() - t0,
                            "val_latent": last, **{f"train_{n}": float(v.detach()) for n, v in loss.items()}})
            if stop_at is not None and last <= stop_at:
                break
    log.info("phase %d (unroll %d): %d iters, %.0f s, val latent %.4f", phase, k, it, time.perf_counter() - t0, last)
    return last


def _fresh(cfg: TrainConfig, ds: Dataset, n_feat: int) -> WorldModel:
    torch.manual_seed(cfg.seed)
    mcfg = ModelConfig(state_dim=n_feat, n_nodes=ds.n_nodes, n_edges=ds.n_edges, latent=cfg.latent,
                       ttf_clip=TTF_CLIP / cfg.stride)
    return WorldModel(mcfg, zero_material=cfg.zero_material)


def train(cfg: TrainConfig) -> TrainResult:
    """Run the three-phase schedule with gate 1 and its fallback; return the trained model."""
    t_start = time.perf_counter()
    torch.set_num_threads(cfg.threads)
    ds = load_dataset()
    silks = load_silks()
    heldout = cfg.heldout_ids or tuple(e["id"] for e in silks if e["heldout"])
    splits = make_splits(ds, heldout, cfg.split_seed, cfg.val_fraction)
    norm = fit_normaliser(ds, splits["train"])
    n_feat = ds.features.shape[2]
    n_pos = 3 * ds.n_nodes
    val_rng = np.random.default_rng(cfg.split_seed + 1)
    val_b = Batcher(ds, norm, splits["val"], val_rng, cfg.stride)
    val_set = val_b.windows(splits["val"][val_rng.integers(0, splits["val"].size, cfg.val_windows)],
                            val_rng.integers(0, T_FRAMES - cfg.stride, cfg.val_windows), 1)
    history: list[dict] = []
    gate1: dict = {}
    lr = cfg.lr
    for attempt in (1, 2):
        model = _fresh(cfg, ds, n_feat)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
        batcher = Batcher(ds, norm, splits["train"], np.random.default_rng(cfg.seed), cfg.stride)
        init = val_latent_loss(model, val_set, cfg, n_pos)
        end = _phase(model, opt, batcher, val_set, cfg, cfg.phase_unroll[0], cfg.phase_minutes[0], n_pos,
                     history, 1, stop_at=init / cfg.phase1_target_drop)
        persist = val_persistence_loss(model, val_set)
        gate1 = {"attempt": attempt, "lr": lr, "val_latent_init": init, "val_latent_end": end,
                 "ratio": end / init, "pass": end < 0.5 * init, "val_latent_persistence": persist}
        if cfg.log_gates:
            append_run_log(
                f"- {utc_stamp()} **Gate 1 (learning{', retry at half LR' if attempt == 2 else ''})** — "
                f"normalised val latent loss {init:.4f} at init -> {end:.4f} after single-step phase "
                f"(ratio {end / init:.3f}, need <0.5); for scale, a copy-previous-latent predictor scores "
                f"{persist:.4f} on the same windows; lr {lr:g}, seed {cfg.seed} — "
                f"**{'PASS' if gate1['pass'] else 'FAIL'}**")
        if gate1["pass"]:
            break
        lr *= 0.5
    if not gate1["pass"]:
        gate1["fallback"] = "FALLBACK: latent-loss-flat"
        if cfg.log_gates:
            append_run_log(f"- {utc_stamp()} FALLBACK: latent-loss-flat (gate 1 failed twice; continuing, "
                           "observable head is the deliverable)")
    for phase, (k, minutes) in enumerate(zip(cfg.phase_unroll[1:], cfg.phase_minutes[1:]), start=2):
        _phase(model, opt, batcher, val_set, cfg, k, minutes, n_pos, history, phase)
    final = {"val_latent": val_latent_loss(model, val_set, cfg, n_pos),
             "val_latent_persistence": val_persistence_loss(model, val_set)}
    final["ratio_to_persistence"] = final["val_latent"] / final["val_latent_persistence"]
    res = TrainResult(cfg, model, norm, splits, history, gate1, time.perf_counter() - t_start, final)
    save_checkpoint(res)
    return res


def save_checkpoint(res: TrainResult) -> None:
    res.config.out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": res.model.state_dict(),
        "model_config": asdict(res.model.cfg),
        "zero_material": res.model.zero_material,
        "train_config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(res.config).items()},
        "normaliser": res.norm.as_dict(),
        "splits": {k: v.tolist() for k, v in res.splits.items()},
        "history": res.history,
        "gate1": res.gate1,
        "wall_s": res.wall_s,
        "final": res.final,
    }, res.config.out_path)


def load_checkpoint(path: Path) -> tuple[WorldModel, Normaliser, dict]:
    ck = torch.load(path, weights_only=False)
    model = WorldModel(ModelConfig(**ck["model_config"]), zero_material=ck["zero_material"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, Normaliser.from_dict(ck["normaliser"]), ck


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = TrainConfig()
    append_run_log(f"- {utc_stamp()} Stage 2 training start: seed {cfg.seed}, latent {cfg.latent}, "
                   f"phases {cfg.phase_minutes} min at unroll {cfg.phase_unroll}, batch {cfg.batch}, lr {cfg.lr}")
    res = train(cfg)
    append_run_log(f"- {utc_stamp()} Stage 2 training done in {res.wall_s / 60:.1f} min "
                   f"(train {res.splits['train'].size}, val {res.splits['val'].size}, test "
                   f"{res.splits['test'].size} rollouts; no rollout in two splits)")


if __name__ == "__main__":
    main()
