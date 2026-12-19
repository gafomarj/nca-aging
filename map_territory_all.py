"""Push tests across all solved organisms.   python3 map_territory_all.py  ->  map_territory_all.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nca_aging as m

INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"
GROUPS = [("control (head start)", [f"genome_pre_s{s}" for s in range(30, 40)], "#f47230"),
          ("memory", [f"genome_mem0.02_s{s}" for s in range(30, 40)], "#257de0"),
          ("built from blank egg", [f"genome_fade_L30_s{s}" for s in range(30, 35)], "#008a17")]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})


def load(f):
    d = np.load(f"paper_cache/mt_{f}.npz")
    organs = (d["base_types"][m.TARGET == 2] == 2).mean()
    return d if organs >= 0.9 and d["adult_correct"] >= 0.95 else None   # solved development: organs present


def style(ax, title, lab):
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", fontsize=10)
    ax.text(-0.17, 1.06, lab, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")


fig, axs = plt.subplots(2, 3, figsize=(13, 8.2))
plt.subplots_adjust(hspace=0.45, wspace=0.38)
counts = {}
for gi, (lab, fs, col) in enumerate(GROUPS):
    ds = [(f, d) for f in fs if (d := load(f)) is not None]
    counts[lab] = (len(ds), len(fs))
    off = (gi - 1) * 0.12                                       # small vertical offset so flat lines stay visible
    for f, d in ds:
        axs[0, 0].plot(d["A_cell_init"], d["A_cell_final"] + off, color=col, lw=1.2, alpha=0.8)
        dist = d["B_dist"]; r = d["B_d1_types"] / np.maximum(d["B_d0_types"], 1e-9)
        u = np.unique(dist)
        axs[0, 1].plot([d["B_d0_types"][dist == v].mean() for v in u], [np.median(r[dist == v]) for v in u],
                       color=col, lw=1.2, alpha=0.8)
        tm, tt = d["C_target_margin"], d["C_target_types"]
        axs[0, 2].plot(d["C_ages"], np.abs(tm - tm[:1]).mean((1, 2, 3)), color=col, lw=1.2, alpha=0.8, marker="o", ms=2.5)
        axs[1, 0].plot(d["C_ages"], (tt == m.TARGET).mean((1, 2, 3)), color=col, lw=1.2, alpha=0.8, marker="o", ms=2.5)
        seed = int(f.split("_s")[-1])
        x = gi + np.random.default_rng(seed).uniform(-0.25, 0.25)
        axs[1, 1].scatter(np.full(len(d["O_nb_shift"]), x), d["O_nb_shift"], s=9, color=col, alpha=0.6, lw=0)
        if d["O_nb_shift"].mean() < -0.5:
            axs[1, 1].annotate(f"control s{seed}", (x, d["O_nb_shift"].min()), xytext=(x + 0.35, -2.4),
                               fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))

ax = axs[0, 0]
ax.plot([-6, 6], [-6, 6], ls="--", color=INK2, lw=1); ax.axhline(0, color=INK2, lw=0.6)
ax.set_xlabel("organ margin right after the push"); ax.set_ylabel("organ margin after 200 noise-free steps")
ax.text(-5.8, 4.6, "dashed: settles exactly where pushed", fontsize=7.5, color=INK2)
style(ax, "Push one eye cell", "A")
ax = axs[0, 1]
ax.axhline(1, ls="--", color=INK2, lw=1); ax.set_xscale("log")
ax.text(0.012, 1.03, "push kept entirely", fontsize=7.5, color=INK2, va="bottom")
ax.set_xlabel("size of push (RMS change per type number)"); ax.set_ylabel("fraction of the push left")
style(ax, "Push every cell in a random direction", "B")
ax = axs[0, 2]
ax.set_xlabel("age (steps)"); ax.set_ylabel("mean change in the resting\norgan margin since age 60")
style(ax, "Resting pattern: how far it has moved", "C")
ax = axs[1, 0]
ax.set_xlabel("age (steps)"); ax.set_ylabel("fraction of cells correct\nin the resting pattern")
style(ax, "Resting pattern: how correct it is", "D")
ax = axs[1, 1]
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xticks(range(3)); ax.set_xticklabels(["control", "memory", "blank egg"])
ax.set_ylabel("change in the 8 neighbours'\nresting organ margin")
style(ax, "Push one organ cell to margin 1:\neffect on its neighbours", "E")
ax = axs[1, 2]; ax.axis("off")
for i, (lab, fs, col) in enumerate(GROUPS):
    n, tot = counts[lab]
    ax.plot([0.02, 0.12], [0.85 - 0.12 * i] * 2, color=col, lw=2.5, transform=ax.transAxes)
    ax.text(0.16, 0.85 - 0.12 * i, f"{lab}: {n} organisms\n(solved development, of {tot})", transform=ax.transAxes,
            va="center", fontsize=9)
ax.text(0.02, 0.38, "Each line or dot cluster is one organism.\nEvery test: push, then 200 steps with noise off.\n"
        "In A the three groups are offset by 0.12\nso overlapping flat lines stay visible.\n"
        "C, D: at each age a noisy tissue is copied\nand run without noise; the pattern it\nsettles to is its resting pattern.",
        transform=ax.transAxes, va="top", fontsize=8.5, color=INK2)
fig.savefig("map_territory_all.png", dpi=160, bbox_inches="tight")
print("wrote map_territory_all.png", counts)
