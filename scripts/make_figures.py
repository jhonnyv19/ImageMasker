"""Regenerate every figure used in the README.

Reads numbers and mask arrays from assets/data/, so the figures are reproducible without
the training checkpoints.

    python scripts/make_figures.py
"""
import json
import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ASSETS = os.path.join(ROOT, "assets")

# Text and axis colors
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e3e3e1"
# Series colors
SERIES = {"per-block": "#2a78d6", "random": "#eb6834", "top-k": "#1baf7a"}


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)


def up(mask, side=32):
    """[256] patch mask -> [32,32,1] pixel mask (patch size 2)."""
    return np.kron(mask.reshape(16, 16), np.ones((side // 16, side // 16)))[..., None]


def fig_hero(out):
    """Random vs global top-k vs per-block at 6.25%, through the same frozen MAE."""
    d = np.load(os.path.join(ASSETS, "data", "threeway_625.npz"))
    n = min(6, d["images"].shape[0])
    groups = [("Random\n(baseline)", "rand"),
              ("Global top-k\n(top-16 anywhere)", "topk"),
              ("Per-block\n(top-1 per 4×4-patch block)", "strat")]

    fig, axes = plt.subplots(n, 7, figsize=(11.0, 1.42 * n))
    for r in range(n):
        img = np.transpose(d["images"][r], (1, 2, 0))
        ax = axes[r, 0]
        ax.imshow(np.clip(img, 0, 1), interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if r == 0:
            ax.set_title("Original", fontsize=8.5, color=INK, pad=10)

        for gi, (_, key) in enumerate(groups):
            m = up(d[f"{key}_mask"][r])
            # Composite: original pixels at retained patches, decoder output elsewhere.
            # The MAE decoder is not trained to reconstruct visible patches.
            comp = m * img + (1 - m) * np.transpose(d[f"{key}_recon"][r], (1, 2, 0))
            for j, p in enumerate([img * m, comp]):
                ax = axes[r, 1 + gi * 2 + j]
                ax.imshow(np.clip(p, 0, 1), interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if r == 0:
                    ax.set_title("Retained" if j == 0 else "Reconstruction", fontsize=8.5, color=INK, pad=10)

    fig.subplots_adjust(left=.005, right=.995, top=.855, bottom=.02, wspace=.05, hspace=.05)
    for gi, (name, _) in enumerate(groups):
        a, b = axes[0, 1 + gi * 2].get_position(), axes[0, 2 + gi * 2].get_position()
        fig.text((a.x0 + b.x1) / 2, .90, name, ha="center", va="bottom", fontsize=9.5, color=INK)
        x0 = a.x0 - .006
        fig.add_artist(plt.Line2D([x0, x0], [.02, .885], color=GRID, lw=1))
    fig.suptitle("Selection rules at k = 16 of 256 patches (6.25%), frozen MAE",
                 fontsize=11.5, color=INK, y=.982)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def fig_dispersion(res, out):
    """Error reduction vs. dispersion of the kept patches at k = 16."""
    r = res["rate_0.0625"]
    rand = r["random_ungated"]
    # Label offsets are set per point so labels do not overlap the line.
    pts = [
        (r["topk"]["dispersion"], r["topk"]["val_mse"], "global top-k",
         (12, -4), "left"),
        (r["stratified_block8_per4"]["dispersion"], r["stratified_block8_per4"]["val_mse"],
         "per-block,\n8×8-patch blocks, top-4", (12, -40), "left"),
        (1.0, rand, "random", (0, -34), "center"),
        (st.mean(r["stratified_ungated"]["dispersion"]),
         st.mean(r["stratified_ungated"]["seeds"]), "per-block,\n4×4-patch blocks, top-1",
         (-10, 4), "right"),
    ]
    xs = [p[0] for p in pts]
    ys = [100 * (1 - p[1] / rand) for p in pts]

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.axhline(0, color=MUTED, lw=1, ls="--", zorder=1)
    ax.plot(xs, ys, "-", color=SERIES["per-block"], lw=2, zorder=2)
    ax.plot(xs, ys, "o", color=SERIES["per-block"], ms=9, mec="white", mew=2, zorder=3)

    for (x, _, lab, off, ha), y in zip(pts, ys):
        val = "baseline" if abs(y) < 1e-9 else f"{y:+.1f}%"
        ax.annotate(f"{lab}\n{val}", (x, y), textcoords="offset points",
                    xytext=off, ha=ha, fontsize=8, color=INK, linespacing=1.35)

    ax.set_xlabel("Dispersion of retained patches  (1.0 = uniform random selection)",
                  fontsize=9, color=INK, labelpad=9)
    ax.set_ylabel("Error reduction vs. random", fontsize=9, color=INK, labelpad=8)
    ax.set_title("Reconstruction error vs. dispersion, k = 16",
                 fontsize=11.5, color=INK, pad=14)
    ax.text(0.68, ax.get_ylim()[0], "more clustered", fontsize=7.5, color=MUTED,
            ha="left", va="bottom")
    ax.text(1.13, ax.get_ylim()[0], "more dispersed", fontsize=7.5, color=MUTED,
            ha="right", va="bottom")
    ax.set_yticks([-25, -20, -15, -10, -5, 0, 5, 10, 15, 20])
    ax.set_yticklabels([f"{v:+d}%" if v else "0" for v in
                        [-25, -20, -15, -10, -5, 0, 5, 10, 15, 20]])
    ax.margins(x=.16, y=.22)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def fig_ordering(res, out):
    """The same ordering under three different conditions."""
    cond = res["ordering_invariance_0.0625"]
    rows = [("Frozen decoder,\nMSE", "frozen_decoder_mse"),
            ("Adapted decoder,\nMSE", "adapted_decoder_mse"),
            ("LPIPS objective", "lpips")]
    # Random is the zero line, so it has no bar.
    series = [("per-block", "stratified", SERIES["per-block"]),
              ("global top-k", "topk", SERIES["random"])]

    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    h = 0.30
    for gi, (_, key) in enumerate(rows):
        base = cond[key]["random"]
        for si, (label, jkey, colour) in enumerate(series):
            # Error reduction relative to the row's random baseline, which puts the three
            # metrics on one axis.
            v = 100 * (1 - cond[key][jkey] / base)
            y = gi + (si - 0.5) * h
            ax.barh(y, v, height=h * 0.82, color=colour, zorder=3,
                    label=label if gi == 0 else None)
            ax.text(v + (1.0 if v >= 0 else -1.0), y, f"{v:+.0f}%", va="center",
                    ha="left" if v >= 0 else "right", fontsize=8.5, color=INK, zorder=4)

    ax.axvline(0, color=INK, lw=1.2, zorder=2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("← worse than random          error reduction vs. random          better than random →",
                  fontsize=9, color=INK, labelpad=9)
    ax.set_title("Error reduction vs. random under decoder adaptation and LPIPS, k = 16",
                 fontsize=11.5, color=INK, pad=26)
    ax.set_xlim(-34, 26)
    ax.set_xticks([-30, -20, -10, 0, 10, 20])
    ax.set_xticklabels([f"{v:+d}%" if v else "random\nbaseline" for v in [-30, -20, -10, 0, 10, 20]])
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=2,
                    frameon=False, fontsize=9, handlelength=1.1, columnspacing=2.2)
    for t in leg.get_texts():
        t.set_color(INK)
    _clean(ax)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def main():
    with open(os.path.join(ASSETS, "data", "results.json")) as f:
        res = json.load(f)
    fig_hero(os.path.join(ASSETS, "hero_selection_comparison.png"))
    fig_dispersion(res, os.path.join(ASSETS, "dispersion_vs_performance.png"))
    fig_ordering(res, os.path.join(ASSETS, "ordering_invariance.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
