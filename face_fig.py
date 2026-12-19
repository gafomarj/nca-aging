"""Directional-sensing face organisms (16x16, blank egg): damage, noise, grid sizes.  python3 face_fig.py -> face.png"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
INK2 = "#6b6b6b"
TISSUE = ListedColormap(["#ffffff", "#3b2a6b", "#f2d16b", "#d43d3d"])
plt.rcParams.update({"font.size": 9})
import os
TAG = os.environ.get("FACE_TAG", "_f16w_dir"); BEST = int(os.environ.get("FACE_BEST", 83))
SEEDS = [int(v) for v in os.environ.get("FACE_SEEDS", "80,82,83").split(",")]
OUT = os.environ.get("FACE_OUT", "face.png")
A = np.load(f"paper_cache/dissect{TAG}_s{BEST}.npz")
DAMAGE = ["organ wiped", "organ made body", "extra organ", "left half wiped", "all wiped", "all scrambled"]
LAB = {"organ wiped": "organs wiped", "organ made body": "organs made face", "extra organ": "extra organ patch",
       "left half wiped": "left half wiped", "all wiped": "whole tissue wiped", "all scrambled": "whole tissue scrambled"}
DCOL = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#d62728", "#7f7f7f"]
SHOW = [0, 1, 3, 10, 50, 300]; times = list(A["dmg_snap_times"])
fig = plt.figure(figsize=(12, 12.5))
gs = fig.add_gridspec(3, 1, height_ratios=[1.75, 0.8, 0.5], hspace=0.28)
top = gs[0].subgridspec(len(DAMAGE), len(SHOW) + 1, width_ratios=[1.4] + [1] * len(SHOW), wspace=0.05, hspace=0.1)
for i, name in enumerate(DAMAGE):
    ax = fig.add_subplot(top[i, 0]); ax.axis("off")
    ax.text(0.95, 0.5, LAB[name], ha="right", va="center", fontsize=9.5, color=DCOL[i], transform=ax.transAxes)
    for j, t in enumerate(SHOW):
        ax = fig.add_subplot(top[i, j + 1]); ax.imshow(A[f"dmg_snap_{name}"][times.index(t)], cmap=TISSUE, vmin=-1, vmax=2)
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title("damage" if t == 0 else f"+{t} steps", fontsize=9)
mid = gs[1].subgridspec(1, 3, wspace=0.3)
ax = fig.add_subplot(mid[0])
for i, name in enumerate(DAMAGE):
    y = A[f"dmg_{name}"].mean(1); ax.plot(np.arange(len(y)), y, color=DCOL[i], lw=1.8)
ax.set_xscale("symlog", linthresh=3); ax.set_ylim(0, 1); ax.set_xlabel(f"steps after damage (s{BEST})"); ax.set_ylabel("cells correct")
ax.set_title("Recovery from damage", loc="left")
ax = fig.add_subplot(mid[1])
for s, c in zip(SEEDS, plt.cm.tab10.colors):
    e = np.load(f"paper_cache/dissect{TAG}_s{s}.npz")
    ax.plot(e["xis"], e["noise_organ"], "o-", color=c, lw=1.8, ms=4, label=f"s{s}")
ax.axvline(0.125, color=INK2, lw=0.8, ls=":"); ax.text(0.135, 0.45, "noise used\nin evolution", fontsize=8, color=INK2)
ax.set_xscale("log"); ax.set_ylim(0, 1.05); ax.set_xlabel("noise"); ax.set_ylabel("organ cells present at step 3000")
ax.legend(frameon=False, fontsize=7.5, ncol=2); ax.set_title("Noise tolerance", loc="left")
ax = fig.add_subplot(mid[2])
for s, c in zip(SEEDS, plt.cm.tab10.colors):
    e = np.load(f"paper_cache/dissect{TAG}_s{s}.npz")
    ax.plot(e["xis"], e["noise_correct"], "o-", color=c, lw=1.8, ms=4)
ax.set_xscale("log"); ax.set_ylim(0, 1.05); ax.set_xlabel("noise"); ax.set_ylabel("all cells correct at step 3000")
ax.set_title("(each organism's adult pattern = its ceiling)", loc="left", fontsize=8.5)
bot = gs[2].subgridspec(1, len(A["sizes"]) + 1, width_ratios=[1.4] + [1] * len(A["sizes"]), wspace=0.1)
ax = fig.add_subplot(bot[0]); ax.axis("off"); ax.text(0.95, 0.5, f"s{BEST} grown from a\nblank egg on other\ngrid sizes (step 300)", ha="right", va="center", fontsize=9, transform=ax.transAxes)
for j, S in enumerate(A["sizes"]):
    ax = fig.add_subplot(bot[j + 1]); ax.imshow(A[f"grid_{S}"][0], cmap=TISSUE, vmin=-1, vmax=2); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{S}×{S}", fontsize=9)
fig.savefig(OUT, dpi=140, bbox_inches="tight"); print("wrote", OUT)
