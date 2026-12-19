"""Long lives of locked organisms.   python3 flips_fig.py  ->  flips.png"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"
C = "paper_cache/flips_genome_"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
PANELS = [
    ("Memory, noise-free record", [f"mem0.02_s{s}" for s in range(30, 40)], "#257de0"),
    ("Built from blank egg", [f"fade_L30_s{s}" for s in range(30, 35)], "#008a17"),
    ("Test bed, random start (8×8)", [f"g8t_s{s}" for s in range(60, 80)], "#7a5af5"),
    ("Memory noise 0.125", [f"mem0.02_mxi0.125_s{s}" for s in range(30, 40)], "#e34948"),
    ("Memory noise 0.25", [f"mem0.02_mxi0.25_s{s}" for s in range(30, 40)], "#e34948"),
    ("Memory noise 0.5", [f"mem0.02_mxi0.5_s{s}" for s in range(30, 40)], "#e34948"),
    ("Memory noise 1", [f"mem0.02_mxi1.0_s{s}" for s in range(30, 40)], "#e34948"),
    ("Control (head start), for comparison", [f"pre_s{s}" for s in (32, 33, 34, 35, 37, 39)], "#f47230"),
]


def style(ax, title):
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", fontsize=9.5)


fig = plt.figure(figsize=(13, 9.6))
gs = fig.add_gridspec(3, 4, hspace=0.6, wspace=0.32, height_ratios=[1, 1, 1.1])
for k, (title, fs, col) in enumerate(PANELS):
    ax = fig.add_subplot(gs[k // 4, k % 4])
    n = 0
    for f in fs:
        if not os.path.exists(C + f + ".npz"):
            continue
        d = np.load(C + f + ".npz")
        if "pre_s" not in f and (d["organs"][0][0] < 0.9 or d["adult_correct"] < 0.95):   # never formed organs
            continue
        n += 1
        ax.plot(d["times"], d["organs"][:, 0], color=col, lw=1.2, alpha=0.8)
    ax.set_ylim(-0.04, 1.06); ax.set_xlim(0, 20000 if "Control" not in title else 3000)
    ax.set_xlabel("age (steps)")
    if k % 4 == 0:
        ax.set_ylabel("fraction of organ cells present")
    style(ax, f"{title}\n{n} organisms, noise 0.125")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:g}k" if v else "0"))

# --- the steady state at higher noise for the noise-free locked groups -------------------------------
ax = fig.add_subplot(gs[2, 0:2])
xis = [0.125, 0.25, 0.4, 0.6, 0.8]
for title, fs, col in PANELS[:3]:
    early, late = [], []
    for f in fs:
        if not os.path.exists(C + f + ".npz"):
            continue
        d = np.load(C + f + ".npz")
        if d["organs"][0][0] < 0.9 or d["adult_correct"] < 0.95:
            continue
        t = d["times"]
        early.append(d["wrong"][(t > 1000) & (t <= 3000)].mean(0)); late.append(d["wrong"][t > 18000].mean(0))
    e, l = np.mean(early, 0), np.mean(late, 0)
    ax.plot(xis, e, color=col, lw=1.5, ls="--", marker="o", ms=3)
    ax.plot(xis, l, color=col, lw=2, marker="o", ms=4, label=title)
ax.set_xlabel("noise level ξ (normal: 0.125)"); ax.set_ylabel("cells of the wrong type\n(mean over lives)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.text(0.98, 0.04, "dashed: ages 1k–3k    solid: ages 18k–20k", transform=ax.transAxes, ha="right", fontsize=8, color=INK2)
style(ax, "Noise-free record: wrong cells vs noise level,\nat ages 1k–3k and 18k–20k")

# --- how each organism's cells change type -----------------------------------------------------------
ax = fig.add_subplot(gs[2, 2:4])
groups = [("control (head start)", [f"pre_s{s}" for s in (32, 33, 34, 35, 37, 39)], "#f47230", "o"),
          ("memory noise 0.125", [f"mem0.02_mxi0.125_s{s}" for s in range(30, 40)], "#f2a3a3", "s"),
          ("memory noise 0.25", [f"mem0.02_mxi0.25_s{s}" for s in range(30, 40)], "#e86b6b", "s"),
          ("memory noise 0.5", [f"mem0.02_mxi0.5_s{s}" for s in range(30, 40)], "#c73232", "s"),
          ("memory noise 1", [f"mem0.02_mxi1.0_s{s}" for s in range(30, 40)], "#7a1414", "s")]
for lab, fs, col, mk in groups:
    X, Y = [], []
    for f in fs:
        if not os.path.exists(C + f + ".npz"):
            continue
        d = np.load(C + f + ".npz"); sel = d["pre_xi"] == 0.125
        if sel.sum() < 10:                     # too few type changes to say anything
            continue
        X.append((d["pre50"][sel] >= 5.5).mean()); Y.append(d["returns"][0].sum() / d["flips"][0].sum())
    ax.scatter(X, Y, s=45, color=col, marker=mk, label=lab, edgecolor="white", lw=0.8, zorder=3)
ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("fraction of type changes where the cell was still at its\nmaximum margin (≥ 5.5 of 6) 50 steps earlier")
ax.set_ylabel("fraction of type changes\nlater undone")
ax.text(0.82, 0.06, "sudden and\npermanent →", transform=ax.transAxes, ha="right", fontsize=8.5, color=INK2)
ax.text(0.10, 0.97, "← gradual, and mostly\n    undone (flickering)", transform=ax.transAxes, va="top", fontsize=8.5, color=INK2)
ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
style(ax, "How cells change type, one dot per organism\n(noise 0.125; organisms with at least 10 type changes)")
fig.savefig("flips.png", dpi=160, bbox_inches="tight")
print("wrote flips.png")
