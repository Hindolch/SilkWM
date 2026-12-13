"""Stage 3: render the four demo shots from saved arrays and cut the video.

    python src/render.py

Frames are drawn with matplotlib: one figure per shot, created once, one LineCollection
per panel whose segments, colours and widths are updated each frame. Each shot is written
straight into an imageio writer (imageio-ffmpeg's bundled binary, H.264) as its own clip
under frames/clips/ (git-ignored). The 40 s cut and the loop are then assembled from those
clips by stream copy, so every frame is encoded exactly once.

Reads only saved arrays and files: data/web.json, data/silks.json, data/rollouts/,
results/rollouts/, results/metrics.json. Never runs the simulator or the model. Every
number drawn on screen is read from results/metrics.json.

Colour contract: one strain ramp (fraction of the silk's failure strain, 0 -> 1), dark
background, thin bright threads; red only for model predictions.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import subprocess

import imageio.v2 as imageio
import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from contract import (  # noqa: E402
    HELDOUT_DIR, RESULTS_DIR, ROOT, TRAIN_DIR, WEB_JSON, append_run_log, rollout_filename,
    utc_stamp,
)
from materials import load_silks  # noqa: E402

log = logging.getLogger("render")

FRAMES_DIR: Path = ROOT / "frames"
DEMO_DIR: Path = ROOT / "demo"
BG = "#0b0e14"
TEXT = "#d8dde6"
MUTED = "#8b93a3"
PRED_RED = "#ff3b30"          # model predictions only
MASS = "#e8e8e8"
# The one strain ramp: low (slack/unloaded) -> high (at failure strain). No red in it.
STRAIN_RAMP = LinearSegmentedColormap.from_list("strain", ["#5d8fd8", "#45bde3", "#62e0cc", "#cdf5a0", "#fff8cf"])
WIDTH_PT = {0: 1.0, 1: 0.7, 2: 1.6}    # radial, spiral, frame: width from cross-section


@dataclass(frozen=True)
class RenderConfig:
    width: int = 1280
    height: int = 720
    fps: int = 30
    dpi: int = 100
    seconds: dict = None   # set in default_config()
    elevation_deg: float = 38.0
    azimuth_deg: float = 20.0


def default_config() -> RenderConfig:
    return RenderConfig(seconds={"web": 6, "drop": 10, "two_silks": 10, "money_shot": 14})


# ----------------------------------------------------------------- data access


@dataclass(frozen=True)
class Scene:
    """Everything the shots read, loaded once from disk."""

    edges: np.ndarray
    rest_pos: np.ndarray
    rest_length: np.ndarray
    material_id: np.ndarray
    radius: float
    landing_nodes: list[int]
    silks: dict[str, dict]
    metrics: dict
    no_anticipation: bool


def load_scene() -> Scene:
    web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    return Scene(
        edges=np.asarray(web["edges"]), rest_pos=np.asarray(web["rest_pos"]),
        rest_length=np.asarray(web["rest_length"]), material_id=np.asarray(web["material_id"]),
        radius=float(web["web_radius"]), landing_nodes=list(web["landing_nodes"]),
        silks={e["id"]: e for e in load_silks()}, metrics=metrics,
        no_anticipation=not metrics["gate2"]["pass"],
    )


def load_sim(silk: str, node: int, case: int) -> dict[str, np.ndarray]:
    name = rollout_filename(silk, node, case)
    path = TRAIN_DIR / name if (TRAIN_DIR / name).exists() else HELDOUT_DIR / name
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def projector(cfg: RenderConfig) -> np.ndarray:
    """Fixed oblique projection (2, 3): rotate about z by azimuth, tilt by elevation."""
    a, e = math.radians(cfg.azimuth_deg), math.radians(cfg.elevation_deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0],
                     [math.sin(a) * math.sin(e), math.cos(a) * math.sin(e), math.cos(e)]])


def strain_of(pos: np.ndarray, scene: Scene) -> np.ndarray:
    d = pos[scene.edges[:, 1]] - pos[scene.edges[:, 0]]
    return np.linalg.norm(d, axis=1) / scene.rest_length - 1.0


# ------------------------------------------------------------------ drawing


@dataclass
class Panel:
    """One drawing area: its axes, the line collection and the mass marker."""

    ax: plt.Axes
    lines: LineCollection
    mass: plt.Line2D


def make_figure(cfg: RenderConfig, n_panels: int, scene: Scene, proj: np.ndarray) -> tuple[plt.Figure, list[Panel]]:
    fig = plt.figure(figsize=(cfg.width / cfg.dpi, cfg.height / cfg.dpi), dpi=cfg.dpi, facecolor=BG)
    panels = []
    w = 1.0 / n_panels
    rest2 = scene.rest_pos @ proj.T
    xr = np.abs(rest2[:, 0]).max() * 1.08
    ytop = rest2[:, 1].max() * 1.10
    ybot = rest2[:, 1].min() - 0.75 * scene.radius
    for i in range(n_panels):
        ax = fig.add_axes((i * w, 0.13, w, 0.80))
        ax.set_facecolor(BG)
        ax.set_axis_off()
        aspect = (w * cfg.width) / (0.80 * cfg.height)
        half_w = max(xr, 0.5 * (ytop - ybot) * aspect)
        ax.set_xlim(-half_w, half_w)
        ax.set_ylim(ybot, ytop)
        lc = LineCollection([], capstyle="round")
        ax.add_collection(lc)
        (mass,) = ax.plot([], [], "o", ms=9, color=MASS, zorder=5)
        panels.append(Panel(ax, lc, mass))
    return fig, panels


def draw_web(panel: Panel, pos: np.ndarray, strain: np.ndarray, fail: float, visible: np.ndarray,
             scene: Scene, proj: np.ndarray, zoom: float = 1.0, brightness: float = 1.0) -> None:
    p2 = (pos @ proj.T) * zoom
    seg = np.stack([p2[scene.edges[:, 0]], p2[scene.edges[:, 1]]], axis=1)[visible]
    frac = np.clip(strain / fail, 0.0, 1.0)[visible]
    rgba = STRAIN_RAMP(frac)
    rgba[:, :3] *= brightness
    panel.lines.set_segments(seg)
    panel.lines.set_color(rgba)
    panel.lines.set_linewidth(np.array([WIDTH_PT[int(m)] for m in scene.material_id[visible]]))


def set_mass(panel: Panel, xyz: np.ndarray | None, proj: np.ndarray, zoom: float = 1.0) -> None:
    if xyz is None:
        panel.mass.set_data([], [])
    else:
        p = (xyz @ proj.T) * zoom
        panel.mass.set_data([p[0]], [p[1]])


def grab(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


class FrameSink:
    """Streams frames of one shot straight into an H.264 writer (imageio-ffmpeg)."""

    def __init__(self, path: Path, fps: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.n = path, 0
        self.writer = imageio.get_writer(path, fps=fps, codec="libx264", pixelformat="yuv420p", quality=8,
                                         macro_block_size=16, ffmpeg_log_level="error")

    def add(self, img: np.ndarray, repeat: int = 1) -> None:
        for _ in range(repeat):
            self.writer.append_data(img)
            self.n += 1

    def close(self) -> None:
        self.writer.close()


def caption(fig: plt.Figure, text: str, sub: str = "") -> tuple:
    t1 = fig.text(0.5, 0.075, text, ha="center", va="center", color=TEXT, fontsize=17)
    t2 = fig.text(0.5, 0.032, sub, ha="center", va="center", color=MUTED, fontsize=11.5)
    return t1, t2


def frame_schedule(n_sim: int, n_video: int, slow: tuple[int, int] | None = None, slow_factor: float = 1.0) -> list[int]:
    """Map video frames to sim frames; optional slow-motion window [a, b) of sim frames."""
    weights = np.ones(n_sim)
    if slow is not None:
        weights[slow[0]:slow[1]] = slow_factor
    cum = np.concatenate([[0.0], np.cumsum(weights)])
    targets = np.linspace(0.0, cum[-1], n_video, endpoint=False)
    return [int(min(np.searchsorted(cum, t, side="right") - 1, n_sim - 1)) for t in targets]


# ------------------------------------------------------------------- shots


class Shot(Protocol):
    name: str

    def render(self, sink: FrameSink) -> dict:
        """Write this shot's frames; return a summary for the log."""
        ...


def _silk_label(silk: dict) -> str:
    return f"{silk['species']}"


@dataclass(frozen=True)
class MoneyShot:
    """Shot 4: simulator vs model, frame-locked; countdown on the model side."""

    cfg: RenderConfig
    scene: Scene
    name: str = "money_shot"

    def render(self, sink: FrameSink) -> dict:
        sc, cfg, m = self.scene, self.cfg, self.scene.metrics
        proj = projector(cfg)
        s4 = m["shot4"]
        with np.load(RESULTS_DIR / "rollouts" / f"{s4['rollout']}.npz") as z:
            r = {k: z[k] for k in z.files}
        silk = sc.silks[s4["silk"]]
        fail = float(silk["failure_strain"])
        n_sim = int(m["render_frames"])
        total = cfg.seconds["money_shot"] * cfg.fps
        fig, (left, right) = make_figure(cfg, 2, sc, proj)
        left.ax.text(0.5, 0.97, "simulator", transform=left.ax.transAxes, ha="center", color=MUTED, fontsize=13)
        right.ax.text(0.5, 0.97, "world model (open-loop from contact)", transform=right.ax.transAxes,
                      ha="center", color=MUTED, fontsize=13)
        node = int(r["drop"][2])
        pred = float(s4["predicted_first_rupture"])
        actual = int(s4["actual_first_rupture"])
        if sc.no_anticipation:
            caption(fig, f"{_silk_label(silk)} — held-out silk, never seen in training",
                    "Strain field only. Failure timing is not yet predicted by the model.")
            overlay = right.ax.text(0.5, 0.06, "", transform=right.ax.transAxes, ha="center", color=TEXT, fontsize=14)
            # Stage 4, E7: the shot shows a held-out silk, so overlay the held-out (test) curve
            # from metrics.json (pooled over both held-out silks), not the validation curve.
            curve = m["test"]["rmse_curve"]
            freeze_at = None
        else:
            caption(fig, f"{_silk_label(silk)} — held-out silk, never seen in training",
                    f"predicted first rupture: frame {pred:.0f}    actual: frame {actual}    (frames from contact)")
            overlay = right.ax.text(0.5, 0.06, "", transform=right.ax.transAxes, ha="center", color=PRED_RED,
                                    fontsize=26, fontweight="bold")
            freeze_at = min(int(math.ceil(pred)), n_sim - 1)
        freeze = cfg.fps if freeze_at is not None else 0
        sched = frame_schedule(n_sim, total - freeze)
        frozen = False
        for t in sched:
            draw_web(left, r["sim_pos"][t], r["sim_strain"][t], fail, ~r["sim_ruptured"][t], sc, proj)
            set_mass(left, r["sim_pos"][t][node], proj)
            mpos = r["model_pos"][t]
            draw_web(right, mpos, strain_of(mpos, sc), fail, np.ones(len(sc.edges), bool), sc, proj)
            set_mass(right, mpos[node], proj)
            if sc.no_anticipation:
                overlay.set_text(f"open-loop RMSE / web radius: {curve[t]:.3f}")
            else:
                overlay.set_text(f"failure in {max(pred - t, 0.0):.0f} frames")
            img = grab(fig)
            if freeze_at is not None and t >= freeze_at and not frozen:
                sink.add(img, repeat=1 + freeze)
                frozen = True
            else:
                sink.add(img)
        plt.close(fig)
        return {"rollout": s4["rollout"], "silk": s4["silk"], "frames": sink.n, "freeze_at_sim_frame": freeze_at,
                "version": "strain-field (no-anticipation)" if sc.no_anticipation else "countdown"}


@dataclass(frozen=True)
class WebShot:
    """Shot 1: radials draw in, then the spiral, then the web takes its strain colouring."""

    cfg: RenderConfig
    scene: Scene
    name: str = "web"

    def render(self, sink: FrameSink) -> dict:
        sc, cfg = self.scene, self.cfg
        proj = projector(cfg)
        s4 = sc.metrics.get("shot4", {})
        silk = sc.silks[s4.get("silk", next(iter(sc.silks)))]
        node, case = sc.landing_nodes[0], 0
        settled = load_sim(silk["id"], node, case)["pos"][0]
        fail = float(silk["failure_strain"])
        total = cfg.seconds["web"] * cfg.fps
        fig, (panel,) = make_figure(cfg, 1, sc, proj)
        caption(fig, f"An orb web of {_silk_label(silk)} silk",
                "Silk properties: Spider Silkome MaSp table (lamm-mit/silkome-masp, Creative Commons BY-NC)")
        radial = sc.material_id != 1
        spiral = ~radial
        order_r = np.argsort(np.linalg.norm(sc.rest_pos[sc.edges].mean(axis=1), axis=1)[radial], kind="stable")
        order_s = np.arange(int(spiral.sum()))
        n_r, n_s, n_settle = int(0.35 * total), int(0.35 * total), total - int(0.35 * total) * 2
        zero = np.zeros(len(sc.edges))
        idx_r, idx_s = np.flatnonzero(radial)[order_r], np.flatnonzero(spiral)[order_s]
        for k in range(n_r):
            vis = np.zeros(len(sc.edges), bool)
            vis[idx_r[: int(round((k + 1) / n_r * idx_r.size))]] = True
            draw_web(panel, sc.rest_pos, zero, fail, vis, sc, proj, brightness=0.8)
            sink.add(grab(fig))
        for k in range(n_s):
            vis = radial.copy()
            vis[idx_s[: int(round((k + 1) / n_s * idx_s.size))]] = True
            draw_web(panel, sc.rest_pos, zero, fail, vis, sc, proj, brightness=0.8)
            sink.add(grab(fig))
        strain = strain_of(settled, sc)
        for k in range(n_settle):
            a = (k + 1) / n_settle
            pos = (1 - a) * sc.rest_pos + a * settled
            draw_web(panel, pos, a * strain, fail, np.ones(len(sc.edges), bool), sc, proj, brightness=0.8 + 0.2 * a)
            sink.add(grab(fig))
        plt.close(fig)
        return {"silk": silk["id"], "frames": sink.n}


@dataclass(frozen=True)
class DropShot:
    """Shot 2: a mass falls off-centre, strain spreads, a thread ruptures; slow motion there."""

    cfg: RenderConfig
    scene: Scene
    name: str = "drop"

    def choose(self) -> tuple[str, int, int]:
        """Rule: the calibration (median-stiffness training) silk, case 0, the landing node
        farthest from the hub whose rollout ruptures."""
        cal = json.loads((WEB_JSON.parent / "calibration.json").read_text(encoding="utf-8"))
        silk = cal["calibration_silk"]
        by_r = sorted(self.scene.landing_nodes, key=lambda n: -np.linalg.norm(self.scene.rest_pos[n]))
        for n in by_r:
            if int(load_sim(silk, n, 0)["first_rupture"]) >= 0:
                return silk, n, 0
        return silk, by_r[0], 0

    def render(self, sink: FrameSink) -> dict:
        sc, cfg = self.scene, self.cfg
        proj = projector(cfg)
        sid, node, case = self.choose()
        r = load_sim(sid, node, case)
        silk = sc.silks[sid]
        fail = float(silk["failure_strain"])
        total = cfg.seconds["drop"] * cfg.fps
        n_fall = cfg.fps
        fig, (panel,) = make_figure(cfg, 1, sc, proj)
        caption(fig, f"A mass lands off-centre on {_silk_label(silk)} silk",
                "thread colour: strain as a fraction of failure strain; snapped threads vanish")
        height = float(r["drop"][1])
        start = r["pos"][0][node]
        for k in range(n_fall):  # free fall from the drop height to contact
            a = (k + 1) / n_fall
            zoom = 1.0 + 0.12 * (k / total)
            draw_web(panel, r["pos"][0], r["strain"][0], fail, ~r["ruptured"][0], sc, proj, zoom=zoom)
            set_mass(panel, start + np.array([0.0, 0.0, height * (1 - a * a)]), proj, zoom=zoom)
            sink.add(grab(fig))
        fr = int(r["first_rupture"])
        slow = (max(fr - 8, 0), min(fr + 16, len(r["pos"]))) if fr >= 0 else None
        sched = frame_schedule(len(r["pos"]), total - n_fall, slow, slow_factor=4.0)
        for k, t in enumerate(sched):
            zoom = 1.0 + 0.12 * ((k + n_fall) / total)
            draw_web(panel, r["pos"][t], r["strain"][t], fail, ~r["ruptured"][t], sc, proj, zoom=zoom)
            set_mass(panel, r["pos"][t][node], proj, zoom=zoom)
            sink.add(grab(fig))
        plt.close(fig)
        return {"rollout": rollout_filename(sid, node, case), "frames": sink.n}


@dataclass(frozen=True)
class TwoSilksShot:
    """Shot 3: identical web and drop; stiffest vs most extensible training silk."""

    cfg: RenderConfig
    scene: Scene
    name: str = "two_silks"

    def render(self, sink: FrameSink) -> dict:
        sc, cfg = self.scene, self.cfg
        proj = projector(cfg)
        train = [e for e in sc.silks.values() if not e["heldout"]]
        stiff = max(train, key=lambda e: e["E1"])
        ext = max(train, key=lambda e: e["failure_strain"])
        node, case = DropShot(cfg, sc).choose()[1], 5
        ra, rb = load_sim(stiff["id"], node, case), load_sim(ext["id"], node, case)
        total = cfg.seconds["two_silks"] * cfg.fps
        fig, (pa, pb) = make_figure(cfg, 2, sc, proj)
        pa.ax.text(0.5, 0.97, f"stiffest: {_silk_label(stiff)}", transform=pa.ax.transAxes, ha="center",
                   color=MUTED, fontsize=13)
        pb.ax.text(0.5, 0.97, f"most extensible: {_silk_label(ext)}", transform=pb.ax.transAxes, ha="center",
                   color=MUTED, fontsize=13)
        caption(fig, "Same geometry, same drop, different silk")
        for t in frame_schedule(len(ra["pos"]), total):
            draw_web(pa, ra["pos"][t], ra["strain"][t], float(stiff["failure_strain"]), ~ra["ruptured"][t], sc, proj)
            set_mass(pa, ra["pos"][t][node], proj)
            draw_web(pb, rb["pos"][t], rb["strain"][t], float(ext["failure_strain"]), ~rb["ruptured"][t], sc, proj)
            set_mass(pb, rb["pos"][t][node], proj)
            sink.add(grab(fig))
        plt.close(fig)
        return {"stiff": stiff["id"], "extensible": ext["id"], "node": node, "case": case, "frames": sink.n}


_SHOTS: dict[str, Callable[[RenderConfig, Scene], Shot]] = {
    "web": WebShot,
    "drop": DropShot,
    "two_silks": TwoSilksShot,
    "money_shot": MoneyShot,
}


def make_shot(kind: str, cfg: RenderConfig, scene: Scene) -> Shot:
    """Factory for the four shots."""
    try:
        return _SHOTS[kind](cfg, scene)
    except KeyError:
        raise ValueError(f"unknown shot {kind!r}; known: {sorted(_SHOTS)}")


# ------------------------------------------------------------------- encode


CLIPS_DIR: Path = FRAMES_DIR / "clips"


def concat_clips(clips: list[Path], out: Path) -> dict:
    """Join same-codec clips by stream copy (no re-encode) with the bundled ffmpeg."""
    out.parent.mkdir(parents=True, exist_ok=True)
    listing = CLIPS_DIR / f"{out.stem}_list.txt"
    listing.write_text("".join(f"file '{c.as_posix()}'\n" for c in clips), encoding="utf-8", newline="\n")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
    n, secs = imageio_ffmpeg.count_frames_and_secs(str(out))
    return {"path": str(out.relative_to(ROOT)).replace("\\", "/"), "frames": n, "seconds": secs,
            "mb": out.stat().st_size / 1e6}


def still(video: Path, seconds: float, out: Path) -> None:
    """Grab one still for checking the cut: -ss before -i (fast seek), no re-encode of the video."""
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{seconds:.3f}",
                    "-i", str(video), "-frames:v", "1", str(out)], check=True)


def main(kinds: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = default_config()
    scene = load_scene()
    order = kinds or ["money_shot", "web", "drop", "two_silks"]   # shot 4 first (time cap)
    for kind in order:
        sink = FrameSink(CLIPS_DIR / f"{kind}.mp4", cfg.fps)
        info = make_shot(kind, cfg, scene).render(sink)
        sink.close()
        info["seconds"] = sink.n / cfg.fps
        append_run_log(f"- {utc_stamp()} Stage 3 shot rendered: {kind} — {json.dumps(info)}")
        log.info("%s: %s", kind, info)


def cut() -> None:
    """Assemble demo/silk_mvp_40s.mp4 (shots 1-4) and demo/money_shot_loop.mp4 (shot 4)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    clips = [CLIPS_DIR / f"{k}.mp4" for k in ("web", "drop", "two_silks", "money_shot")]
    full = concat_clips(clips, DEMO_DIR / "silk_mvp_40s.mp4")
    loop = concat_clips([CLIPS_DIR / "money_shot.mp4"], DEMO_DIR / "money_shot_loop.mp4")
    append_run_log(f"- {utc_stamp()} Stage 3 cut: {json.dumps(full)}; {json.dumps(loop)} (stream copy, encoded once "
                   f"via {Path(imageio_ffmpeg.get_ffmpeg_exe()).name})")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["cut"]:
        cut()
    else:
        main(sys.argv[1:] or None)
