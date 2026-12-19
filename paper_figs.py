"""Figures made only for the paper.  python3 paper_figs.py  -> paper/fig_mechanism.png"""
import os

import numpy as np

import paper_stats as ps
import paper_extra as pe

INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"
SOLVED_CTRL = [32, 33, 34, 35, 37, 39]


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)


def mechanism(out="paper/fig_mechanism.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))

    # A: one genome, score after development at several noise levels
    ax = axes[0]; style(ax)
    d = np.load("tests_data.npz")
    xis = [0.0, 0.03, 0.06, 0.1, 0.125, 0.2]
    blues = ["#222222", "#cfe3fa", "#9cc5f3", "#5fa0ea", "#257de0", "#0e3d7e"]
    for xi, c in zip(xis, blues):
        y = ps.smooth25(d[f"t1_xi{xi}"].mean(0)) / 256
        ax.plot(np.arange(len(y)), y, color=c, lw=2, label=f"ξ = {xi:g}" + (" (no noise)" if xi == 0 else ""))
    ax.axvline(35, color=INK2, lw=0.8, ls=":")
    ax.set_xlim(0, 1500); ax.set_ylim(0.55, 1.02)
    ax.set_xlabel("time step", fontsize=9, color=INK); ax.set_ylabel("pattern score / 256", fontsize=9, color=INK)
    ax.set_title("A  Noise after development (one genome)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")

    # B: organ lifetime vs noise, 6 genomes
    ax = axes[1]; style(ax)
    for s in SOLVED_CTRL:
        r = np.load(f"{ps.CACHE}/genome_pre_s{s}.npz")
        L = [pe.median_life(r["organ_xi125"]), pe.median_life(r["organ_xi200"])]
        ok = [(x, l) for x, l in zip((0.125, 0.2), L) if np.isfinite(l)]
        if ok:
            ax.plot(*zip(*ok), color="#9c9c9c", marker="o", ms=6, lw=1.5)
    xx = np.array([0.1, 0.25])
    for k in (6, 10):
        ax.plot(xx, k / xx**2, color=INK2, lw=0.9, ls="--")
    ax.text(0.105, 10 / 0.105**2, "T = 10/ξ²", fontsize=8, color=INK2, va="bottom")
    ax.text(0.105, 6 / 0.105**2 * 0.82, "T = 6/ξ²", fontsize=8, color=INK2, va="top")
    ax.set_xscale("log"); ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    ax.xaxis.set_major_locator(FixedLocator([0.1, 0.125, 0.15, 0.2, 0.25]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.1", "0.125", "0.15", "0.2", "0.25"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("noise ξ (log)", fontsize=9, color=INK); ax.set_ylabel("median organ lifetime, steps (log)", fontsize=9, color=INK)
    ax.set_title("B  Lifetime ∝ 1/ξ² (6 genomes)", fontsize=10, color=INK, loc="left")

    # C: neutral drift: organ margin before vs after 100 noise-free steps
    ax = axes[2]; style(ax)
    rng = np.random.default_rng(0)
    X, Y = [], []
    for s in SOLVED_CTRL:
        r = np.load(f"{ps.CACHE}/noreturn_genome_pre_s{s}.npz")
        sel = (r["visible"] >= 0.5) & (r["kept"] >= 0.5)
        x, y = r["margin"][sel], r["relax_margin_100"][sel]
        i = rng.choice(len(x), min(600, len(x)), replace=False)
        X.append(x[i]); Y.append(y[i])
    X, Y = np.concatenate(X), np.concatenate(Y)
    ax.scatter(X, Y, s=6, color="#9c9c9c", alpha=0.5, lw=0)
    lim = [min(X.min(), Y.min()) - 0.2, max(X.max(), Y.max()) + 0.2]
    ax.plot(lim, lim, color=INK, lw=1, ls="--")
    ax.text(lim[0] + 0.3, lim[1] - 0.3, "dashed: y = x\n(deviation kept exactly)", ha="left", va="top", fontsize=8, color=INK)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("organ margin during a noisy life", fontsize=9, color=INK)
    ax.set_ylabel("same tissue after 100 noise-free steps", fontsize=9, color=INK)
    ax.set_title("C  No restoring force (6 genomes)", fontsize=10, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(out, dpi=200, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    os.makedirs("paper", exist_ok=True)
    mechanism()
