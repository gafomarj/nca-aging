"""8x8 blank-egg organisms (no guidance signal): development snapshots and lives.  -> g8blank_life.png
   run g8life.py first for each genome (paper_cache/life_*.npz)."""
import os
import subprocess
import sys

import numpy as np

CACHE = "paper_cache"
PREFIX = os.environ.get("FIG_PREFIX", "g8blank")            # g8blank (window 30-40) or g8repro (window 40-150)
WIN = (30, 40) if PREFIX == "g8blank" else (40, 150)
TIMES = [0, 1, 2, 3, 5, 10, 20, 40, 100, 150, 300, 1500] if os.environ.get("FIG_PREFIX", "g8blank") != "g8blank" else [0, 1, 2, 3, 5, 10, 20, 40, 100, 300, 1500]


def frozen(path, out):
    """50 noisy lives with the memory frozen at its step-40 value."""
    from map_territory import set_env
    d = np.load(path); set_env(d)
    import nca_aging as m
    n = m.NCA(d["G"][None]); n.reset(batch=50); rng = np.random.default_rng(1)
    org, held = [], None
    for t in range(0, 1501):
        if t > 0:
            n.step(rng)
            if t == WIN[1]:
                held = n.mem.copy()
            if t > WIN[1]:
                n.mem = held.copy()
        if t % 5 == 0:
            g = m.cell_types(n.c)
            org.append(((g == 2) & (m.TARGET == 2)).sum((1, 2)) / (m.TARGET == 2).sum())
    np.savez(out, org=np.array(org))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"
    TISSUE = ListedColormap(["#3b2a6b", "#f2d16b", "#d43d3d"])
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    dev = []                                                     # organisms with the organ at step 35
    for arm in (PREFIX, PREFIX + "_mem"):
        for s in range(60, 70):
            d = np.load(f"{CACHE}/life_{arm}_s{s}.npz")
            o = d["org_on"][WIN[0] // 5:WIN[1] // 5 + 1].mean(1)
            if o.max() >= 0.5 and np.abs(np.diff(o)).mean() < 0.3:       # built the organ in the window (and not a blinker)
                dev.append((arm, s, d))
    procs = []
    for arm, s, _ in dev:
        out = f"{CACHE}/frozen_{arm}_s{s}.npz"
        if arm.endswith("mem") and not os.path.exists(out):
            procs.append(subprocess.Popen([sys.executable, __file__, "frozen", f"genome_{arm}_s{s}.npz", out]))
    for p in procs:
        p.wait()

    col = {PREFIX: "#008a17", PREFIX + "_mem": "#257de0"}
    name = {PREFIX: "no memory", PREFIX + "_mem": "memory"}
    fig = plt.figure(figsize=(13, 3.0 + 0.95 * len(dev)))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95 * len(dev), 3.0], hspace=0.28)
    gA = gs[0].subgridspec(len(dev), len(TIMES), wspace=0.08, hspace=0.12)
    for i, (arm, s, d) in enumerate(dev):
        for j, t in enumerate(TIMES):
            ax = fig.add_subplot(gA[i, j])
            ax.imshow(d[f"g{t}_on"][0], cmap=TISSUE, vmin=0, vmax=2, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(col[arm]); sp.set_linewidth(1.5)
            if i == 0:
                ax.set_title(f"step {t}", fontsize=8.5)
            if j == 0:
                ax.set_ylabel(f"{name[arm]}\ns{s}", fontsize=8.5, color=col[arm], rotation=0, ha="right", va="center")
    fig.text(0.5, 0.995, "Growth from a blank egg, no guidance signal (one life each, noise 0.125); "
             f"organisms that built the organ during the scored window", ha="center", va="top", fontsize=10)
    gB = gs[1].subgridspec(1, 3, wspace=0.3)
    titles = ["Noise kept on", f"Noise switched off after step {WIN[1]}", f"Memory organisms: memory frozen at step {WIN[1]}"]
    for k in range(3):
        ax = fig.add_subplot(gB[0, k])
        for arm, s, d in dev:
            t = d["times"]
            if k == 0:
                y = d["org_on"].mean(1)
            elif k == 1:
                y = d["org_off"].mean(1)
            else:
                if not arm.endswith("mem"):
                    continue
                ax.plot(t, d["org_on"].mean(1), color=col[arm], lw=1, ls=":", alpha=0.7)
                y = np.load(f"{CACHE}/frozen_{arm}_s{s}.npz")["org"].mean(1)
            ax.plot(t, y, color=col[arm], lw=1.5, alpha=0.85)
            ax.annotate(f"s{s}", (t[-1], y[-1]), xytext=(3, 0), textcoords="offset points", fontsize=7, color=col[arm],
                        va="center")
        ax.axvspan(*WIN, color=GRID, zorder=0)
        ax.set_xscale("symlog", linthresh=50); ax.set_xlim(0, 1700); ax.set_ylim(-0.04, 1.06)
        ax.set_xticks([0, 40, 150, 300, 1000]); ax.set_xticklabels(["0", "40", "150", "300", "1000"])
        ax.set_xlabel("age (steps)"); ax.set_title(titles[k], loc="left", fontsize=9.5)
        if k == 0:
            ax.set_ylabel("fraction of organ cells present\n(mean of 50 lives)")
            ax.text(np.sqrt(WIN[0] * WIN[1]), 0.03, "scored\nwindow", ha="center", fontsize=7, color=INK2)
        if k == 2:
            ax.text(0.98, 0.04, f"dotted: memory updating normally\nsolid: memory frozen at step {WIN[1]}",
                    transform=ax.transAxes, ha="right", fontsize=7.5, color=INK2)
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.savefig(f"{PREFIX}_life.png", dpi=160, bbox_inches="tight")
    print(f"wrote {PREFIX}_life.png")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "frozen":
        frozen(sys.argv[2], sys.argv[3])
    else:
        main()
