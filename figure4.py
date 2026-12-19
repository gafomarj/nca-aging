"""Reproduce Figure 4: an NCA evolved for t_D = 35 steps, run unchanged for t_A = 1500."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nca_aging as m

TISSUE = ListedColormap(["#3b2a6b", "#f2d16b", "#d43d3d"])   # background, face, organs
HL = ["#257de0", "#f2a600", "#008a17", "#ec4647"]             # validated categorical slots
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SNAPS = [0, 35, 250, 500, 750, 1000, 1250, 1500]


def pick_highlights(scores):
    late = scores[:, 500:].mean(1)            # long-term fitness
    order = np.argsort(late)
    best, worst = order[-1], order[0]
    med = np.argsort(np.abs(late - np.median(late)))
    mids = [i for i in med if i not in (best, worst)][:2]
    return [best, mids[0], mids[1], worst], late


def smooth(x, w=15):
    """trailing moving average (removes step-to-step flicker of single cells)"""
    k = np.ones(w) / w
    return np.concatenate([x[:w - 1], np.convolve(x, k, mode="valid")])


def describe(i, organs, T, face=None, over=None):
    lost = [k for k in m.ORGANS if organs[k][i, -200:].mean() < 0.5]
    tail = "; face outline erodes" if face is not None and face[i] < 0.9 else ""
    if over is not None and over[i] > 0.3:
        return f"organ tissue overgrows the face ({over[i]:.0%} of face cells by t=1500)"
    if not lost:
        return "keeps all organs" + tail
    first = {}
    for k in lost:
        sm = np.convolve(organs[k][i], np.ones(25) / 25, mode="same")   # smooth out flicker
        ok = sm >= 0.5
        if not ok[m.T_DEV:m.T_DEV + 50].any():
            first[k] = None                                             # never formed
        else:
            last_ok = m.T_DEV + np.flatnonzero(ok[m.T_DEV:-100]).max()
            first[k] = int(last_ok)
    parts = [f"never forms {k}" if first[k] is None else f"loses {k} (~t={first[k]})"
             for k in sorted(lost, key=lambda k: -1 if first[k] is None else first[k])]
    return ", ".join(parts) + tail


def main(genome_path, out="figure4.png", start_p=None):
    d = np.load(genome_path)
    G = d["G"]
    if start_p is None and "start_p" in d.files and np.isfinite(d["start_p"]):
        start_p = float(d["start_p"])
    scores, organs, snaps = m.lifetime(G, n_runs=50, T=m.T_LIFE, snap_times=SNAPS,
                                       start_p=start_p)
    hl, late = pick_highlights(scores)
    # fraction of face (type 1) cells still correct at the end, per run
    g_end = snaps[SNAPS[-1]]
    face = (g_end[:, m.TARGET == 1] == 1).mean(1)
    over = (g_end[:, m.TARGET == 1] == 2).mean(1)      # face cells turned into organ type
    np.savez(out.replace(".png", "_data.npz"), scores=scores, highlights=hl,
             **{f"organ_{k.replace(' ', '_')}": v for k, v in organs.items()})

    labels = ["highest long-term fitness", "near-average", "near-average", "lowest long-term fitness"]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig = plt.figure(figsize=(10, 8.6))
    gs = fig.add_gridspec(5, len(SNAPS) + 1, height_ratios=[1, 1, 1, 1, 3.4],
                          width_ratios=[1] * len(SNAPS) + [0.05], hspace=0.12, wspace=0.08,
                          left=0.08, right=0.97, top=0.93, bottom=0.07)
    for r, (i, col) in enumerate(zip(hl, HL)):
        for c, t in enumerate(SNAPS):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(snaps[t][i], cmap=TISSUE, vmin=0, vmax=2, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(col); s.set_linewidth(2)
            if r == 0:
                ax.set_title(f"t = {t}", fontsize=9, color=INK2)
            if c == 0:
                ax.set_ylabel(f"run {i}", color=INK, fontsize=9)
    ax = fig.add_subplot(gs[4, :len(SNAPS)])
    t = np.arange(scores.shape[1])
    for s in scores:
        ax.plot(t, smooth(s), color="#cfcfcf", lw=0.6, zorder=1)
    ax.plot(t, smooth(scores.mean(0)), color=INK, lw=1.5, ls="--", zorder=3, label="mean of 50 runs")
    for i, col, lab in zip(hl, HL, labels):
        ax.plot(t, smooth(scores[i]), color=col, lw=2, zorder=4,
                label=f"run {i}: {lab}; {describe(i, organs, m.T_LIFE, face, over)}")
    ax.axvline(m.T_DEV, color=INK2, lw=1, ls=":")
    ylo = min(100, np.floor(smooth(scores.min(0)).min() / 50) * 50)
    ax.text(m.T_DEV + 12, ylo + 0.06 * (262 - ylo), "end of development (t_D = 35):\nthe only time evolution selects",
            color=INK2, fontsize=8, va="bottom")
    ax.axhline(256, color=GRID, lw=1, zorder=0)
    ax.set_xlim(0, m.T_LIFE); ax.set_ylim(ylo, 262)
    ax.set_xticks(SNAPS)
    ax.set_xlabel("NCA time step")
    ax.set_ylabel("score = 2·(correct cells) − 256\n(max 256; 15-step moving average)")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    # put the legend in whichever right-hand corner the curves leave empty
    late_mean = scores[:, -300:].mean()
    ax.legend(loc="upper right" if late_mean < (ylo + 262) / 2 else "lower right",
              frameon=False, fontsize=8)
    title = ("Figure 4 (reproduction): an NCA evolved to grow a smiley face in 35 steps, "
             "run unchanged for 1500 steps (50 noise realisations)")
    if start_p is not None:
        title = (f"Extension: NCA trained from a face with {start_p:.0%} of cells randomised "
                 f"(fresh each time); 50 runs, each from its own corrupted start")
    if not os.environ.get("NO_TITLE"):
        fig.suptitle(title, fontsize=10.5)
    fig.savefig(out, dpi=160)
    print("long-term (t>=500) mean score per run: mean %.1f, min %.1f, max %.1f"
          % (late.mean(), late.min(), late.max()))
    for i in hl:
        print(f"run {i}: late {late[i]:.1f}; {describe(i, organs, m.T_LIFE, face, over)}")
    fin = {k: (v[:, -1] >= 0.5).mean() for k, v in organs.items()}
    print("fraction of runs with organ intact at t=1500:", {k: round(f, 2) for k, f in fin.items()})


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "genome.npz",
         sys.argv[2] if len(sys.argv) > 2 else "figure4.png",
         float(sys.argv[3]) if len(sys.argv) > 3 else None)
