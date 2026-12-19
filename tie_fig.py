"""Organisms evolved with ties counted as wrong (8x8 test bed, blank egg, window 40-150).
   python3 tie_fig.py -> tie.png"""
import numpy as np, matplotlib
def sm(y, k=7, keep=5):
    z = np.convolve(np.pad(y, (k//2, k//2), mode="edge"), np.ones(k)/k, mode="valid")
    z[:keep] = y[:keep]          # do not smooth the first points (development)
    return z
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"
TISSUE = ListedColormap(["#ffffff", "#3b2a6b", "#f2d16b", "#d43d3d"])   # -1 (tie) white
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
SEEDS = [62, 67, 60, 73]
COL = {62: "#1f77b4", 67: "#2ca02c", 60: "#d62728", 73: "#ff7f0e"}
fig = plt.figure(figsize=(12, 7.2))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.45, wspace=0.28)
# A: organ over life, noise on (solid) and off after 150 (dashed)
ax = fig.add_subplot(gs[0, 0])
for s in SEEDS:
    d = np.load(f"paper_cache/life_g8tie_s{s}.npz"); t = d["times"]
    ax.plot(t, sm(d["org_on"].mean(1)), color=COL[s], lw=2, label=f"s{s}")
    ax.plot(t, sm(d["org_off"].mean(1)), color=COL[s], lw=1.4, ls=(0, (2, 1.5)), alpha=0.9)
ax.axvspan(40, 150, color=GRID, zorder=0); ax.text(95, 0.04, "scored", ha="center", fontsize=8, color=INK2)
ax.set_xscale("symlog", linthresh=50); ax.set_ylim(0, 1.05); ax.set_xlabel("step"); ax.set_ylabel("organ cells present")
ax.set_title("A  Organ over a life", loc="left", fontsize=9.5)
ax.legend(frameon=False, fontsize=8, loc="center left")
# B: recovery after the whole tissue is wiped / organ turned into body
ax = fig.add_subplot(gs[0, 1])
for s in SEEDS:
    e = np.load(f"paper_cache/dissect_g8tie_s{s}.npz")
    tt = e["dmg_snap_times"]
    for name, ls in (("all wiped", "-"), ("organ made body", ":")):
        y = sm(e[f"dmg_{name}"].mean(1), 5); x = np.arange(len(y))
        ax.plot(x, y, color=COL[s], lw=2 if ls == "-" else 1.5, ls=ls)
ax.set_xscale("symlog", linthresh=5); ax.set_ylim(0, 1.05); ax.set_xlabel("steps after damage"); ax.set_ylabel("cells correct")
ax.set_title("B  Repair after damage at step 200", loc="left", fontsize=9.5)
# C: noise tolerance
ax = fig.add_subplot(gs[0, 2])
for s in SEEDS:
    e = np.load(f"paper_cache/dissect_g8tie_s{s}.npz")
    ax.plot(e["xis"], e["noise_organ"], "o-", color=COL[s], lw=2, ms=4)
ax.axvline(0.125, color=INK2, lw=0.8, ls=":"); ax.text(0.135, 0.5, "noise used\nin evolution", fontsize=8, color=INK2)
ax.set_xscale("log"); ax.set_ylim(0, 1.05); ax.set_xlabel("noise"); ax.set_ylabel("organ cells present at step 3000")
ax.set_title("C  Noise tolerance", loc="left", fontsize=9.5)
# D: grids of other sizes for s62 and s67
sub = gs[1, :].subgridspec(2, 7, wspace=0.08, hspace=0.25)
for i, s in enumerate((62, 67)):
    e = np.load(f"paper_cache/dissect_g8tie_s{s}.npz")
    for j, S in enumerate(e["sizes"]):
        ax = fig.add_subplot(sub[i, j]); ax.imshow(e[f"grid_{S}"][0], cmap=TISSUE, vmin=-1, vmax=2)
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title(f"{S}×{S}", fontsize=9)
        if j == 0: ax.set_ylabel(f"s{s}", fontsize=10, color=COL[s])
fig.text(0.125, 0.47, "D  The same network grown from a blank egg on grids of other sizes (step 300, no noise). "
         "Purple background, yellow body, red organ, white tie.", fontsize=9.5)
fig.savefig("tie.png", dpi=150, bbox_inches="tight"); print("wrote tie.png")
