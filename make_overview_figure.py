"""README overview figure: what goes in, what the model does, and what came out.

    python make_overview_figure.py            # writes results/overview.png
    python make_overview_figure.py --help

Needs experiment 1's rollouts and every experiment's results.json. The thread law, the web and the
result panel are drawn from those files. Nothing is typed in by hand except the box labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from contract import WEB_JSON  # noqa: E402
from render import RenderConfig, projector  # noqa: E402

BG = "#FAFAF8"
INK = "#2b2b2b"
MUTED = "#6b6b66"
EDGE = "#c9c9c2"
BOX = "#ffffff"
# Arm colours match the experiment figures (exp_01_scale_species.py).
SEQ, CTL, ORACLE = "#257de0", "#f47230", "#00b894"
RAMP_STOPS = ("#adada7", "#d98a4e", "#c0561c", "#7a2a0c")      # strain ramp of make_web_overview.py
ARMS = {"exp1": ("sequence", "control"), "exp2": ("grounded", "grounded_control"),
        "exp3": ("repertoire", "repertoire_control")}


def box(ax, x: float, y: float, w: float, h: float, title: str, body: str = "", fc: str = BOX,
        ec: str = EDGE, title_color: str = INK, fs: float = 10.0) -> None:
    """Rounded box with a bold title and an optional muted body, in data units."""
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
    if body:
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=fs, weight="bold", color=title_color)
        ax.text(x + w / 2, y + h - 4.6, body, ha="center", va="top", fontsize=fs - 1.5, color=MUTED,
                linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, weight="bold", color=title_color)


def arrow(ax, p0: tuple[float, float], p1: tuple[float, float], color: str = MUTED, lw: float = 1.0,
          rad: float = 0.0) -> None:
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--rollouts-dir", type=Path, default=ROOT / "data" / "sim" / "exp1")
    ap.add_argument("--rollout", default="sp003_n018_c4", help="the drop drawn in the simulator box")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "overview.png")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap

    res = {k: json.loads((args.results_dir / k / "results.json").read_text(encoding="utf-8")) for k in ARMS}
    web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    with np.load(args.rollouts_dir / f"{args.rollout}.npz") as z:
        pos, strain, rupt = z["pos"].astype(np.float64), z["strain"].astype(np.float64), z["ruptured"]
        material, first = z["material"].astype(np.float64), int(z["first_rupture"])

    fig = plt.figure(figsize=(12, 5.4), dpi=200, facecolor=BG)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 54)
    ax.set_axis_off()

    # Lane labels.
    ax.text(1.5, 51.5, "Model input", fontsize=10.5, weight="bold", color=SEQ, va="center")
    ax.text(1.5, 25.0, "Ground truth", fontsize=10.5, weight="bold", color=INK, va="center")

    # Top lane: sequence -> ESM-2 -> 8 numbers.
    box(ax, 1.5, 37.5, 18, 10.5, "Spidroin sequences", "every sequence\nof the species")
    box(ax, 23.5, 37.5, 19, 10.5, "ESM-2 8M, frozen", "averaged over residues\nand sequences\n320 numbers")
    box(ax, 46.5, 37.5, 15.5, 10.5, "Linear layer", "320 → 8 numbers\nlearned with\nthe model")
    arrow(ax, (19.5, 42.75), (23.5, 42.75))
    arrow(ax, (42.5, 42.75), (46.5, 42.75))

    # Bottom lane: measured properties -> law -> simulator.
    box(ax, 1.5, 4, 18, 18, "Measured fibre\nproperties", "\n\nstrength\nextensibility\nmodulus\ntoughness")
    lx, ly, lw_, lh = 23.5, 4, 19, 18
    box(ax, lx, ly, lw_, lh, "Bilinear thread law", "")
    ax.texts[-1].set_position((lx + lw_ / 2, ly + lh - 1.6))
    ax.texts[-1].set_va("top")
    law_ax = fig.add_axes(((lx + 4.0) / 120, (ly + 3.2) / 54, (lw_ - 7.0) / 120, (lh - 8.0) / 54))
    e1, ey, e2, ef = material
    xs = np.array([0.0, ey, ef])
    ys = np.array([0.0, e1 * ey, e1 * ey + e2 * (ef - ey)])
    law_ax.plot(xs, ys, color=RAMP_STOPS[2], lw=1.2)
    law_ax.plot([ef], [ys[-1]], "o", ms=3.4, mfc=BOX, mec=RAMP_STOPS[2], mew=0.9)
    law_ax.set_xlim(0, ef * 1.12)
    law_ax.set_ylim(0, ys[-1] * 1.2)
    law_ax.set_facecolor("none")
    for s in ("top", "right"):
        law_ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        law_ax.spines[s].set_linewidth(0.6)
        law_ax.spines[s].set_color(MUTED)
    law_ax.set_xticks([ey, ef], [r"$\varepsilon_y$", r"$\varepsilon_f$"])
    law_ax.set_yticks([])
    law_ax.tick_params(axis="x", length=2, width=0.6, colors=MUTED, labelsize=8.5, pad=1)
    law_ax.set_xlabel("strain", fontsize=8, color=MUTED, labelpad=0)
    law_ax.set_ylabel("stress", fontsize=8, color=MUTED, labelpad=1)
    law_ax.text(ey * 1.3, e1 * ey * 0.42, r"$E_1$", fontsize=8.5, color=INK, va="center")
    law_ax.text(0.5 * (ey + ef), (e1 * ey + e2 * (0.5 * (ef - ey))) * 1.12, r"$E_2$", fontsize=8.5, color=INK,
                ha="right", va="bottom")
    arrow(ax, (19.5, 13), (23.5, 13))

    sx, sy, sw, sh = 46.5, 4, 15.5, 18
    box(ax, sx, sy, sw, sh, "Simulator", "")
    ax.texts[-1].set_position((sx + sw / 2, sy + sh - 1.6))
    ax.texts[-1].set_va("top")
    web_ax = fig.add_axes(((sx + 1.0) / 120, (sy + 3.4) / 54, (sw - 2.0) / 120, (sh - 6.6) / 54))
    web_ax.set_axis_off()
    t = first - 1
    p2 = pos[t] @ projector(RenderConfig()).T
    edges = np.asarray(web["edges"])
    keep = ~rupt[t]
    seg = np.stack([p2[edges[:, 0]], p2[edges[:, 1]]], axis=1)[keep]
    ramp = LinearSegmentedColormap.from_list("strain", RAMP_STOPS)
    web_ax.add_collection(LineCollection(seg, colors=ramp(np.clip(strain[t][keep] / ef, 0, 1)), linewidths=0.5))
    web_ax.set_xlim(p2[:, 0].min(), p2[:, 0].max())
    web_ax.set_ylim(p2[:, 1].min(), p2[:, 1].max())
    web_ax.set_aspect("equal", adjustable="box")
    ax.text(sx + sw / 2, sy + 1.4, "a mass lands on the web", ha="center", va="bottom", fontsize=8, color=MUTED)
    arrow(ax, (42.5, 13), (46.5, 13))

    # World model.
    wx, wy, ww, wh = 66, 4, 29, 44.5
    box(ax, wx, wy, ww, wh, "", "", fc="#f3f3ef", ec=EDGE)
    ax.text(wx + ww / 2, wy + wh - 1.6, "World model", ha="center", va="top", fontsize=10.5, weight="bold",
            color=INK)
    # Material input: the three arms.
    chips = [(SEQ, "sequence", "the species' own"), (CTL, "shuffled", "another species' sequence"),
             (ORACLE, "given the true law", "")]
    ax.text(wx + 2, wy + wh - 6.2, "material input, one of", fontsize=8.5, color=MUTED, va="center")
    for i, (c, name, note) in enumerate(chips):
        cy = wy + wh - 10.2 - 3.6 * i
        ax.plot([wx + 2.6], [cy], "o", ms=6, color=c)
        ax.text(wx + 4.2, cy, name, fontsize=9, weight="bold", color=c, va="center")
        ax.text(wx + 11.9, cy, note, fontsize=8.5, color=MUTED, va="center")
    arrow(ax, (62, 42.75), (wx + 1.6, wy + wh - 10.2), color=SEQ, rad=-0.15)
    arrow(ax, (62, 42.75), (wx + 1.6, wy + wh - 13.8), color=CTL, rad=-0.05)
    arrow(ax, (lx + lw_ / 2, ly + lh), (wx + 1.6, wy + wh - 17.4), color=ORACLE, rad=-0.35)
    # Rollout chain.
    cy = 19.5
    ax.text(wx + ww / 2, cy + 7.2, "rolls forward from the contact frame alone", ha="center", fontsize=8.5,
            color=MUTED)
    xs_chain = [wx + 3.5, wx + 11.5, wx + 19.5, wx + 26.5]
    labels = ["$z_0$", "$z_1$", "$z_2$", "$z_{11}$"]
    for i, (x, lab) in enumerate(zip(xs_chain, labels)):
        ax.text(x, cy, lab, ha="center", va="center", fontsize=10.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.35", fc=BOX, ec=EDGE, lw=0.8))
        if i < 3:
            nxt = xs_chain[i + 1]
            if i == 2:
                ax.text((x + nxt) / 2, cy, "···", ha="center", va="center", fontsize=11, color=MUTED)
            else:
                arrow(ax, (x + 2.2, cy), (nxt - 2.2, cy), color=INK, lw=0.9)
                ax.text((x + nxt) / 2, cy + 1.6, "+5 ms", ha="center", va="bottom", fontsize=7.5, color=MUTED)
    ax.text(wx + ww / 2, cy - 4.6, "every step also reads the material input", ha="center", fontsize=8,
            color=MUTED)
    arrow(ax, (sx + sw, 10.5), (xs_chain[0] - 0.2, cy - 2.0), color=MUTED, rad=0.2)
    ax.text(wx + ww / 2, wy + 5.6, "predicts node positions and\nthe time of the first break",
            ha="center", va="center", fontsize=8.5, color=INK, linespacing=1.35)

    # Result panel: first-break error on the held-out species.
    rax = fig.add_axes((102.5 / 120, 16.0 / 54, 16.5 / 120, 23.0 / 54))
    rax.set_facecolor("none")
    rows = {"exp1": 2.0, "exp2": 1.0, "exp3": 0.0}
    for k, y in rows.items():
        seq_arm, ctl_arm = ARMS[k]
        sv = [r["summary"]["first_break_mae_ms"] for r in res[k]["arms"][seq_arm]]
        cv = [r["summary"]["first_break_mae_ms"] for r in res[k]["arms"][ctl_arm]]
        rax.plot([min(sv), max(sv)], [y + 0.14] * 2, color=SEQ, lw=4, solid_capstyle="round")
        rax.plot([min(cv), max(cv)], [y - 0.14] * 2, color=CTL, lw=4, solid_capstyle="round")
        mean = res[k]["arms"][seq_arm][0]["held_out"]["mean_predictor_mae_ms"]
        rax.plot([mean, mean], [y - 0.38, y + 0.38], color=MUTED, lw=1.0, ls=(0, (2, 1.5)))
    oracle = res["exp1"]["arms"]["law_parameters"][0]["summary"]["first_break_mae_ms"]
    rax.plot([oracle], [rows["exp1"]], "o", ms=6, color=ORACLE)
    rax.set_yticks(list(rows.values()), ["Exp. 1", "Exp. 2", "Exp. 3"])
    rax.set_xlim(0, 20)
    rax.set_ylim(-0.6, 2.6)
    rax.set_xticks([0, 5, 10, 15, 20])
    for s in ("top", "right", "left"):
        rax.spines[s].set_visible(False)
    rax.spines["bottom"].set_color(MUTED)
    rax.spines["bottom"].set_linewidth(0.6)
    rax.tick_params(axis="x", colors=MUTED, labelsize=8, length=2, width=0.6)
    rax.tick_params(axis="y", length=0, labelsize=9, colors=INK)
    rax.set_xlabel("first-break error (ms)", fontsize=8.5, color=MUTED, labelpad=2)
    ax.text(110.7, 47.5, "Result", ha="center", va="center", fontsize=10.5, weight="bold", color=INK)
    ax.text(110.7, 43.6, "first-break error on\n15 species never seen\nin training", ha="center", va="center", fontsize=8.5,
            color=MUTED, linespacing=1.3)
    ax.text(110.7, 9.0, "only the model given\nthe true law beats\nguessing the mean", ha="center", va="center", fontsize=8.5,
            weight="bold", color=INK, linespacing=1.3)
    ax.text(110.7, 3.6, "dashed: guessing the mean\nbars: 3 seeds each", ha="center", va="center",
            fontsize=8, color=MUTED, linespacing=1.35)

    # Method, so the figure's provenance travels with the code.
    # Boxes: the pipeline of exp_01_scale_species.py, exp_02_property_prealign.py and exp_03_full_silkome.py.
    #   The input lane is the sequence arm's material path, the ground-truth lane is how every rollout is made.
    # Law and web: the drop sp003_n018_c4 of experiment 1 (Araneus amabilis, held out). The law is drawn from
    #   the rollout's material vector, the web is the last frame before the first break, coloured by strain
    #   over failure strain with the ramp of make_web_overview.py.
    # Result panel: first-break MAE on the 75 held-out rollouts (61 break) from results/exp*/results.json.
    #   Bars span the three seeds of the sequence arm (blue) and the shuffled control (orange). The dashed
    #   mark is each experiment's guess-the-mean baseline. The green dot is the arm given the true law
    #   parameters instead of a sequence (experiment 1, one seed).
    #   In experiment 2 the "sequence" arm is the ridge-grounded one.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
