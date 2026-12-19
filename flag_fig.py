"""Faithful model, 8x8 Czech flag: scoring rule as written vs penalty only while wrong.
   python3 flag_fig.py -> paper/fig_flag.png"""
import os
os.environ["H_TASK"] = "flag8"
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nca_h24 as h

TIMES = [0, 10, 20, 24, 25, 26, 27, 40, 300, 1500]
ROWS = [("as written, run 1", "h24_flag8_R4_s1.npz"), ("as written, run 2", "h24_flag8_R4_s2.npz"),
        ("only while wrong, run 1", "h24_flag8_R4_sub_s1.npz"), ("only while wrong, run 2", "h24_flag8_R4_sub_s2.npz")]
cmap = ListedColormap(["#ffffff", "#d7141a", "#11457e"])


def life(path, xi_after, n=20, T=1500):
    G = np.load(path)["G"][None]
    nca = h.NCA(np.repeat(G, n, 0)); nca.reset(); rng = np.random.default_rng(0)
    acc = np.zeros(T + 1); snaps = {0: h.types(nca.c)[0]}
    acc[0] = (h.types(nca.c) == h.TARGET).mean()
    for t in range(1, T + 1):
        nca.step(rng, xi=h.XI if t <= h.T_DEV else xi_after)
        g = h.types(nca.c); acc[t] = (g == h.TARGET).mean()
        if t in TIMES: snaps[t] = g[0]
    return acc, snaps


fig = plt.figure(figsize=(12, 5.2))
gs = fig.add_gridspec(len(ROWS), len(TIMES) + 2, width_ratios=[1] * len(TIMES) + [0.6, 3.2], wspace=0.08, hspace=0.25)
for r, (lab, path) in enumerate(ROWS):
    acc, snaps = life(path, h.XI)
    acc0, _ = life(path, 0.0)
    for c, t in enumerate(TIMES):
        ax = fig.add_subplot(gs[r, c]); ax.imshow(snaps[t], cmap=cmap, vmin=0, vmax=2)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_color("#9aa4b1"); s.set_linewidth(0.6)
        if r == 0: ax.set_title(f"{t}", fontsize=8, color="#e34948" if t == 25 else "black")
        if c == 0: ax.set_ylabel(lab, fontsize=8, rotation=0, ha="right", va="center")
    ax = fig.add_subplot(gs[r, -1])
    ax.plot(np.arange(1501), acc, color="#257de0", lw=1.0, label="noise kept", alpha=0.8)
    ax.plot(np.arange(1501), acc0, ":", color="#1f2937", lw=1.2, label="noise off after step 25")
    ax.axvline(25, color="#e34948", lw=0.8)
    ax.set_xlim(0, 100); ax.set_ylim(0.4, 1.03)
    ax.text(99, 0.45, f"step 1500: {acc[1500]:.2f} / {acc0[1500]:.2f}", ha="right", fontsize=7, color="#1f2937")
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=7)
    if r < len(ROWS) - 1: ax.set_xticklabels([])
    else: ax.set_xlabel("step", fontsize=8)
    ax.set_ylabel("correct cells", fontsize=7)
    if r == 2: ax.legend(frameon=False, fontsize=7, loc="center right")
fig.savefig("paper/fig_flag.png", dpi=200, bbox_inches="tight"); print("wrote paper/fig_flag.png")
