"""README simulator figure: one drop on a held-out species' web, drawn from real simulator frames.

    python make_web_overview.py            # writes results/web_overview.png
    python make_web_overview.py --banner   # writes results/banner_web.png, one portrait panel for sharing
    python make_web_overview.py --help

Needs the experiment 1 rollouts (``python exp_01_scale_species.py``). Nothing here is a model prediction.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from contract import CALIBRATION_JSON, WEB_JSON  # noqa: E402
from render import RenderConfig, projector  # noqa: E402

BG = "#FAFAF8"
INK = "#2b2b2b"
MUTED = "#6b6b66"
# One sequential ramp, light grey to burnt orange; lightness falls monotonically along it.
RAMP_STOPS = ("#adada7", "#d98a4e", "#c0561c", "#7a2a0c")
BAND = "#f1e2d3"
WIDTH = {"radial": 1.0, "frame": 1.0, "spiral": 0.55}   # points; radials read heavier than the spiral
LATE_MS = 55.0


def bilinear_stress(strain: np.ndarray, e1: float, ey: float, e2: float) -> np.ndarray:
    """Tension-only bilinear law in stress units of E (GPa): slope E1 to the yield strain, then E2."""
    s = np.clip(strain, 0.0, None)
    return np.where(s <= ey, e1 * s, e1 * ey + e2 * (s - ey))


def draw_law_inset(ax, law: dict, band: tuple[float, float] | None, fs: float) -> None:
    """The constitutive law of the silk shown, stopping at the failure point; band = strains this rollout reaches."""
    e1, ey, e2, ef = law["E1"], law["yield_strain"], law["E2"], law["failure_strain"]
    x = np.array([0.0, ey, ef])
    y = bilinear_stress(x, e1, ey, e2) * 1000.0                      # MPa
    ax.set_facecolor("none")
    if band is not None:
        ax.axvspan(band[0], band[1], color=BAND, lw=0, zorder=0)
    ax.plot(x, y, color=RAMP_STOPS[2], lw=1.0, solid_capstyle="round", zorder=2)
    ax.plot([ef], [y[-1]], "o", ms=3.2, mfc=BG, mec=RAMP_STOPS[2], mew=0.9, zorder=3)
    ax.set_xlim(0, ef * 1.15)
    ax.set_ylim(0, y[-1] * 1.18)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
        ax.spines[side].set_color(MUTED)
    ax.set_xticks([ey, ef], [r"$\varepsilon_y$", r"$\varepsilon_f$"])
    ax.set_yticks([])
    ax.tick_params(axis="x", length=2, width=0.6, colors=MUTED, labelsize=fs, pad=1.5)
    ax.set_xlabel("strain", fontsize=fs, color=MUTED, labelpad=1)
    ax.set_ylabel("stress", fontsize=fs, color=MUTED, labelpad=2)
    ax.text(ey * 1.35, e1 * ey * 1000 * 0.45, r"$E_1$", fontsize=fs, color=INK, ha="left", va="center")
    mid = 0.5 * (ey + ef)
    ax.text(mid, bilinear_stress(np.array([mid]), e1, ey, e2)[0] * 1000 * 1.08, r"$E_2$", fontsize=fs, color=INK,
            ha="right", va="bottom")


def draw_banner(out: Path, p2: np.ndarray, strain: np.ndarray, rupt: np.ndarray, edges: np.ndarray,
                widths: np.ndarray, landing: int, law: dict, ramp, norm, t_ms: float) -> None:
    """One portrait panel for sharing: the web just before the first thread breaks, plus a large law inset.

    p2 (N, 2) projected node positions, strain and rupt (E,) for that frame, t_ms its time after contact.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    fig = plt.figure(figsize=(4.0, 5.0), dpi=200, facecolor=BG)
    lo, hi = p2.min(0), p2.max(0)
    pad = 0.03 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    web_w = 0.86
    web_top = 0.895
    web_h = web_w * 4.0 * (hi[1] - lo[1]) / (hi[0] - lo[0]) / 5.0          # axes box matches the data aspect
    ax = fig.add_axes(((1.0 - web_w) / 2, web_top - web_h, web_w, web_h))
    ax.set_axis_off()
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal", adjustable="box")
    keep = ~rupt
    seg = np.stack([p2[edges[:, 0]], p2[edges[:, 1]]], axis=1)[keep]
    colors = ramp(norm(np.clip(strain[keep] / law["failure_strain"], 0.0, 1.0)))
    ax.add_collection(LineCollection(seg, colors=colors, linewidths=widths[keep], capstyle="round"))
    ax.plot(*p2[landing], "o", ms=8, color=INK, zorder=5)

    web_bottom = web_top - web_h
    fig.text(0.5, 0.975, f"{t_ms:.1f} ms after impact,\njust before the first thread snaps", fontsize=11,
             color=INK, ha="center", va="top", linespacing=1.3)
    cax = fig.add_axes((0.22, web_bottom - 0.045, 0.56, 0.016))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=ramp), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks([0, 1.0], labels=["slack", "about to break"])
    cb.ax.tick_params(labelsize=9, colors=MUTED, length=0, pad=3)

    fs = 11.0
    ins = fig.add_axes((0.27, 0.19, 0.5, 0.175))
    draw_law_inset(ins, law, None, fs)
    fig.text(0.5, 0.025, "the four numbers the model had to\nread out of the protein sequence", fontsize=10,
             color=MUTED, ha="center", va="bottom", linespacing=1.35)

    # Method, so the figure's provenance travels with the code.
    # Rollout and frame: sp003_n018_c4 from experiment 1 (Araneus amabilis, held out), frame first_rupture - 1
    #   (frame 67, 33.5 ms after contact), the last frame before any thread breaks, all 231 threads intact.
    #   Positions as stored in the rollout, through the same oblique camera as the README figure, with the
    #   limits fitted to this one frame.
    # Colour and lines: the same ramp, normalisation (strain over failure strain 0.257, clipped to [0, 1]) and
    #   line weights as the README figure. The figure is 4 x 5 inches so those weights survive being shown small.
    # Caption: the one line at the top, its time computed from the frame index and the simulator frame step.
    # Mass: drawn at its landing node, larger than in the README figure so it reads on a phone.
    # Inset: the same bilinear law, parameters from the rollout's material vector, without the shaded strain
    #   band (it covered almost the whole curve and adds little at small size). No panel labels and no other numbers.
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rollouts-dir", type=Path, default=ROOT / "data" / "sim" / "exp1")
    ap.add_argument("--species", type=Path, default=ROOT / "results" / "exp1" / "species.json")
    ap.add_argument("--rollout", default="sp003_n018_c4", help="the unseen-species drop of the comparison figures")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "web_overview.png")
    ap.add_argument("--banner", action="store_true", help="write the single-panel portrait banner instead")
    ap.add_argument("--banner-out", type=Path, default=ROOT / "results" / "banner_web.png")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    frame_ms = 1000.0 * float(json.loads(CALIBRATION_JSON.read_text(encoding="utf-8"))["sim"]["frame_dt"])
    sid = args.rollout.split("_")[0]
    sp = {s["id"]: s for s in json.loads(args.species.read_text(encoding="utf-8"))["species"]}[sid]
    with np.load(args.rollouts_dir / f"{args.rollout}.npz") as z:
        pos, strain, rupt = z["pos"].astype(np.float64), z["strain"].astype(np.float64), z["ruptured"]
        material, drop, first = z["material"].astype(np.float64), z["drop"].astype(np.float64), int(z["first_rupture"])
    law = dict(zip(("E1", "yield_strain", "E2", "failure_strain"), material.tolist()))
    assert np.allclose(material, [sp["E1"], sp["yield_strain"], sp["E2"], sp["failure_strain"]], rtol=1e-6), \
        "rollout law differs from the species table"
    assert first > 0, "pick a rollout in which a thread breaks"
    frames = [0, first - 1, int(round(LATE_MS / frame_ms))]
    fail = law["failure_strain"]
    intact_strain = np.where(rupt, np.nan, strain)
    band = (max(0.0, float(np.nanmin(intact_strain))), float(np.nanmax(intact_strain)))

    edges = np.asarray(web["edges"])
    names = web["material_id_names"]
    widths = np.array([WIDTH[names[str(m)]] for m in web["material_id"]])
    landing = int(drop[2])
    proj = projector(RenderConfig())
    p2 = [pos[t] @ proj.T for t in frames]
    drop_top = (pos[0, landing] + np.array([0.0, 0.0, drop[1]])) @ proj.T      # where the mass fell from
    pts = np.vstack(p2 + [drop_top[None]])
    lo, hi = pts.min(0), pts.max(0)
    pad = 0.04 * (hi - lo)
    lo, hi = lo - pad, hi + pad

    ramp = LinearSegmentedColormap.from_list("strain", RAMP_STOPS)
    norm = Normalize(0.0, 1.0)
    if args.banner:
        draw_banner(args.banner_out, pos[first - 1] @ proj.T, strain[first - 1], rupt[first - 1], edges, widths,
                    landing, law, ramp, norm, (first - 1) * frame_ms)
        return
    fig_w, fig_h = 15.0, 5.0
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200, facecolor=BG)
    panel_w, gap, left, top = 0.27, 0.055, 0.0425, 0.985
    height = panel_w * fig_w * (hi[1] - lo[1]) / (hi[0] - lo[0]) / fig_h     # axes box matches the data aspect
    bottom = top - height
    axes = []
    for i, t in enumerate(frames):
        ax = fig.add_axes((left + i * (panel_w + gap), bottom, panel_w, height))
        ax.set_facecolor(BG)
        ax.set_axis_off()
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal", adjustable="box")
        keep = ~rupt[t]
        seg = np.stack([p2[i][edges[:, 0]], p2[i][edges[:, 1]]], axis=1)[keep]
        colors = ramp(norm(np.clip(strain[t][keep] / fail, 0.0, 1.0)))
        ax.add_collection(LineCollection(seg, colors=colors, linewidths=widths[keep], capstyle="round"))
        if i == 0:
            ax.plot([drop_top[0], p2[0][landing, 0]], [drop_top[1], p2[0][landing, 1]], ls=(0, (2.5, 2.5)),
                    lw=0.7, color=MUTED, alpha=0.7)
        ax.plot(*p2[i][landing], "o", ms=5.5, color=INK, zorder=5)
        stage = ("contact, web at rest" if i == 0 else
                 "just before the first thread breaks" if i == 1 else "after threads have broken")
        ax.text(0.5, -0.03, f"{t * frame_ms:.1f} ms after contact\n{stage}  ·  {int(keep.sum())} of {keep.size} threads intact",
                transform=ax.transAxes, ha="center", va="top", fontsize=10.5, color=INK, linespacing=1.5)
        axes.append(ax)

    cax = fig.add_axes((0.36, bottom - 0.165, 0.28, 0.018))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=ramp), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks([0, 0.5, 1.0], labels=["0 (slack)", "0.5", "1 (breaks)"])
    cb.ax.tick_params(labelsize=8.5, colors=MUTED, length=2, width=0.6)
    cb.set_label("thread strain as a fraction of this silk's failure strain", fontsize=9, color=MUTED, labelpad=3)

    # Law inset, centred in the whitespace beneath the colourbar (on panel 1 it sat on the web and crowded the label).
    fs = 8.0
    ins = fig.add_axes((0.39, 0.06, 0.075, 0.15))
    draw_law_inset(ins, law, band, fs)
    fig.text(0.48, 0.135, "the four numbers the model had to\nread out of the protein sequence",
             fontsize=fs + 0.5, color=MUTED, ha="left", va="center", linespacing=1.4)

    # Method, so the figure's provenance travels with the code.
    # Rollout: sp003_n018_c4 from experiment 1, an unseen species (Araneus amabilis). A 0.287 g mass is dropped from
    #   10 cm onto node 18; frames are 0.5 ms apart; the first thread breaks at frame 68 (34 ms).
    # Frames: 0 (contact; the settled web, all 231 threads intact), first_rupture - 1 (frame 67, 33.5 ms, the
    #   last frame before any thread breaks) and frame 110 (55 ms). Positions are drawn as stored in the rollout,
    #   through the same fixed oblique camera as the comparison figures, with one shared scale for all panels.
    # Colour: each intact thread's strain as stored in the rollout divided by this silk's failure strain
    #   (0.257), clipped to [0, 1]; slack threads (negative strain) are drawn at 0. Same scale in every panel.
    # Mass: drawn at the landing node it rides on. The dashed line in panel 1 is its fall path, 10 cm straight
    #   down, from the drop descriptor stored in the rollout.
    # Inset: the bilinear tension-only law of this silk, with the parameters read from the rollout's material
    #   vector and checked against results/exp1/species.json (E1 6.17 GPa, yield strain 0.0373, E2 3.14 GPa,
    #   failure strain 0.257). Stress is E times strain (no stress ticks: the shape and the four labelled
    #   quantities are the point); the curve stops at the failure point because rupture is permanent.
    #   The shaded band runs from 0 to the largest strain any intact thread reaches in this rollout, over all
    #   120 frames (0.2555), so here it covers almost the whole law; slack threads (negative strain) are not
    #   part of the law and are not shaded. Values are symbols only in the inset; the numbers are in the README
    #   caption. It sits beneath the colourbar: placed on panel 1 it overlapped the web and the panel label.
    # Left out: broken threads (removed, as in the simulator), model predictions of any kind, velocities,
    #   axes, gridlines and a title. Nothing is interpolated or smoothed.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"wrote {args.out}: frames {frames}, intact {[int((~rupt[t]).sum()) for t in frames]}, "
          f"strain band {band[0]:.4f}-{band[1]:.4f}, law {law}")


if __name__ == "__main__":
    main()
