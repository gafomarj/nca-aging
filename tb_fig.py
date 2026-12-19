"""Test bed (8x8): organisms that grow the organ and keep it through step 100, three kinds of egg.
   python3 tb_fig.py -> paper/fig_testbed.png"""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
XIS = [0.15, 0.2, 0.25, 0.3, 0.4]
GROUPS = [("random start (weights only)", "_g8t", range(60, 80), "#257de0"),
          ("egg evolved from random values", "_g8egg", range(60, 70), "#f47230"),
          ("egg evolved from the head start", "_g8egg_pre", range(60, 70), "#008a17")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
for gi, (lab, tag, seeds, col) in enumerate(GROUPS):
    first = True
    for s in seeds:
        d = np.load(f"paper_cache/tb{tag}_s{s}.npz")
        sc = d["score_noisy"]
        if not (sc[:, 35].mean() >= 60 and sc[:, 35:101].mean() >= 0.95 * 64): continue   # grows and keeps it
        T = np.array([np.median(d[f"loss_{x}"]) for x in XIS], float)
        aging = np.isfinite(T[1])                     # loses it at xi = 0.2
        x = gi + (s % 10 - 4.5) * 0.04
        a1.scatter(x, float(d["pinned"]), s=40, facecolor=col if aging else "white", edgecolor=col, lw=1.5, zorder=3)
        if not np.isfinite(T).any(): continue
        a2.plot(XIS, np.where(np.isfinite(T), T, np.nan), "o-", color=col, lw=1.5, ms=4, label=lab if first else None)
        first = False
xx = np.array(XIS); a2.plot(xx, 300 * (xx / 0.2) ** -2, "--", color="#6b7280", lw=1, label="lifetime ∝ 1/ξ² (drift)")
a2.set_xscale("log"); a2.set_yscale("log"); a2.set_xticks(XIS); a2.set_xticklabels([str(x) for x in XIS])
a2.minorticks_off(); a2.set_yticks([100, 200, 500, 1000, 1500]); a2.set_yticklabels(["100", "200", "500", "1000", "1500"]); a2.set_ylim(60, 1600); a2.set_xlabel("noise ξ after development"); a2.set_ylabel("median steps until organ lost")
a2.legend(frameon=False, fontsize=7); a2.set_title("B   organisms that lose the organ", fontsize=9, loc="left")
a1.set_xticks(range(3)); a1.set_xticklabels([g[0].replace(" (", "\n(").replace("evolved ", "evolved\n") for g in GROUPS], fontsize=7)
a1.set_ylabel("fraction of type numbers at ±3 (step 300)"); a1.set_ylim(-0.05, 1.05); a1.set_xlim(-0.5, 2.5)
a1.scatter([], [], s=40, facecolor="#6b7280", edgecolor="#6b7280", label="loses the organ at ξ = 0.2")
a1.scatter([], [], s=40, facecolor="white", edgecolor="#6b7280", lw=1.5, label="keeps it")
a1.legend(frameon=False, fontsize=7, loc="center right"); a1.set_title("A   organisms that grow the organ", fontsize=9, loc="left")
for a in (a1, a2): a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("paper/fig_testbed.png", dpi=200); print("ok")
