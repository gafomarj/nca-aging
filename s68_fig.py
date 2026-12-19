"""Figure for the dissection of the non-ageing organism s68 (and s61 for comparison).
   python3 s68_fig.py  ->  s68.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"
TISSUE = ListedColormap(["#3b2a6b", "#f2d16b", "#d43d3d"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
A = np.load("paper_cache/dissect_s68.npz")
C = np.load("paper_cache/dissect_s61.npz")
DAMAGE = ["organ wiped", "organ made body", "extra organ", "left half wiped", "all wiped", "all scrambled"]
DCOL = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#d62728", "#7f7f7f"]
SHOW = [0, 1, 3, 5, 10, 50]
times = list(A["dmg_snap_times"])

fig = plt.figure(figsize=(12, 11.5))
gs = fig.add_gridspec(2, 1, height_ratios=[1.6, 1], hspace=0.22)
top = gs[0].subgridspec(len(DAMAGE), len(SHOW) + 1, width_ratios=[1.3] + [1] * len(SHOW), wspace=0.05, hspace=0.12)
for i, name in enumerate(DAMAGE):
    ax = fig.add_subplot(top[i, 0]); ax.axis("off")
    ax.text(0.95, 0.5, name, ha="right", va="center", fontsize=9.5, color=DCOL[i], transform=ax.transAxes)
    snaps = A[f"dmg_snap_{name}"]
    for j, t in enumerate(SHOW):
        ax = fig.add_subplot(top[i, j + 1])
        ax.imshow(snaps[times.index(t)], cmap=TISSUE, vmin=0, vmax=2)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(DCOL[i]); s.set_linewidth(1.5)
        if i == 0:
            ax.set_title("damage" if t == 0 else f"+{t} steps", fontsize=9)
fig.text(0.5, 0.965, "Organism s68 (no memory, blank egg, scored over steps 40–150): damage applied to the adult at step 200, noise 0.125",
         ha="center", fontsize=10.5)

bot = gs[1].subgridspec(1, 4, width_ratios=[1.1, 1.1, 0.9, 1.1], wspace=0.5)
ax = fig.add_subplot(bot[0])
for i, name in enumerate(DAMAGE):
    ax.plot(np.arange(301), A[f"dmg_{name}"].mean(1), color=DCOL[i], lw=1.8, label=name)
ax.set_xscale("symlog", linthresh=1); ax.set_xlim(0, 300)
ax.set_xticks([0, 1, 3, 10, 100]); ax.set_xticklabels(["0", "1", "3", "10", "100"])
ax.set_ylim(0.2, 1.03); ax.set_xlabel("steps after damage"); ax.set_ylabel("fraction of cells of the correct type\n(mean of 50 lives)")
ax.set_title("Recovery from damage", loc="left", fontsize=10)
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)

ax = fig.add_subplot(bot[1])
for D, lab, ls in ((A, "s68", "-"), (C, "s61", ":")):
    ax.plot(D["xis"], D["noise_organ"], color="#2b7a3d", lw=1.8 if ls == "-" else 1.2, ls=ls, marker="o", ms=4, label=f"{lab}: organ cells")
    ax.plot(D["xis"], D["noise_correct"], color=INK2, lw=1.8 if ls == "-" else 1.2, ls=ls, marker="s", ms=3.5, label=f"{lab}: all cells")
ax.axvline(0.125, color=INK2, lw=0.8, ls="--"); ax.text(0.14, 0.05, "noise used\nin evolution", fontsize=7.5, color=INK2)
ax.set_xlabel("noise level"); ax.set_ylabel("fraction correct after 3000 steps")
ax.set_ylim(0, 1.05); ax.set_title("Noise tolerance", loc="left", fontsize=10)
ax.legend(fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.12))
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)

sub = bot[2].subgridspec(3, 2, hspace=0.35, wspace=0.12)
for k, S in enumerate([6, 7, 8, 10, 12, 16]):
    ax = fig.add_subplot(sub[k // 2, k % 2])
    ax.imshow(A[f"grid_{S}"][0], cmap=TISSUE, vmin=0, vmax=2)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{S}×{S}", fontsize=8.5, pad=2)
    if k == 0:
        ax.set_title("6×6", fontsize=8.5, pad=2)
        ax.text(0, 1.35, "Other grid sizes\n(blank egg, step 300)", transform=ax.transAxes, fontsize=10, va="bottom")

ax = fig.add_subplot(bot[3])
M = np.array([A[f"c_mean_{k}"][:3] for k in range(3)])
ax.imshow(M, cmap="RdBu_r", vmin=-3, vmax=3)
for a in range(3):
    for b in range(3):
        ax.text(b, a, f"{M[a, b]:+.1f}", ha="center", va="center", fontsize=10, color="white" if abs(M[a, b]) > 2 else INK)
ax.set_xticks(range(3)); ax.set_xticklabels(["bkgd\nnumber", "body\nnumber", "organ\nnumber"], fontsize=8)
ax.set_yticks(range(3)); ax.set_yticklabels(["background\ncells", "body\ncells", "organ\ncells"], fontsize=8.5)
ax.set_title("Adult type numbers (mean)", loc="left", fontsize=10)
ax.text(0.0, -0.42, "Ties at +3 are read as the first type:\n(+3,+3,+3) = background, (−3,+3,+3) = body.",
        transform=ax.transAxes, fontsize=8, color=INK2, va="top")
fig.savefig("s68.png", dpi=150, bbox_inches="tight")
print("wrote s68.png")
