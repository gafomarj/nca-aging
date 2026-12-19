"""Figure for map_territory.py results.   python3 map_territory_fig.py  ->  map_territory.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"
TISSUE = ListedColormap(["#3b2a6b", "#f2d16b", "#d43d3d"])
ORG = [("control (head start)", "genome_pre_s32", "#f47230"),
       ("memory", "genome_mem0.02_s32", "#257de0"),
       ("built from blank egg", "genome_fade_L30_s30", "#008a17")]
D = {lab: np.load(f"paper_cache/mt_{f}.npz") for lab, f, _ in ORG}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})


def style(ax):
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def label(ax, s):
    ax.text(-0.16, 1.06, s, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")


fig = plt.figure(figsize=(11, 11.5))
gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.05], hspace=0.5, wspace=0.42)
gD = gs[2, :].subgridspec(2, 4, hspace=0.06, wspace=0.05)

# ---- A: push one cell / the whole eye, noise off ----------------------------------------------------
for j, (key, title) in enumerate((("cell", "Push one eye cell"), ("eye", "Push all 4 eye cells together"))):
    ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2])
    ax.plot([-6, 6], [-6, 6], ls="--", color=INK2, lw=1)
    ax.text(-5.8, 4.4, "dashed: settles exactly where pushed\ndotted: control eye cell before the push",
            fontsize=7.5, color=INK2, va="top")
    for (lab, f, col), lw, ls, ms in zip(ORG, (2, 2, 4.5), ("-", (0, (4, 2)), "-"), (3.5, 0, 0)):
        d = D[lab]
        ax.plot(d[f"A_{key}_init"], d[f"A_{key}_final"], color=col, lw=lw, ls=ls, marker="o", ms=ms, label=lab,
                zorder=3 if lab == "memory" else 2)
    ax.text(6.1, 5.5, "memory and blank-egg lines overlap at 6", fontsize=7.5, color=INK2, ha="right", va="top")
    ax.axhline(0, color=INK2, lw=0.6); ax.axvline(0, color=INK2, lw=0.6)
    ax.axvline(D[ORG[0][0]]["A_base_margin"], color=ORG[0][2], lw=1, ls=":")
    ax.text(-5.8, 0.2, "eye cell", fontsize=8, color=INK2, va="bottom")
    ax.text(-5.8, -0.2, "not an eye cell", fontsize=8, color=INK2, va="top")
    ax.set_xlim(-6.3, 6.3); ax.set_ylim(-6.5, 6.5)
    ax.set_xlabel("organ margin right after the push")
    ax.set_ylabel("organ margin after 200 noise-free steps")
    ax.set_title(title, loc="left", fontsize=10)
    style(ax)
    if j == 0:
        label(ax, "A")
        ax.legend(frameon=False, fontsize=8, loc="lower right")

# ---- B: random push of the whole tissue --------------------------------------------------------------
ax = fig.add_subplot(gs[1, 0:2]); label(ax, "B")
for lab, f, col in ORG:
    d = D[lab]
    x = d["B_d0_types"]; y = d["B_d1_types"] / np.maximum(d["B_d0_types"], 1e-9)
    dist = d["B_dist"]
    xs = [x[dist == v].mean() for v in np.unique(dist)]
    ys = [np.median(y[dist == v]) for v in np.unique(dist)]
    ax.scatter(x, y, s=5, color=col, alpha=0.25, lw=0)
    ax.plot(xs, ys, color=col, lw=2, marker="o", ms=3.5, label=lab)
ax.axhline(1, ls="--", color=INK2, lw=1)
ax.text(0.022, 1.04, "push kept entirely", fontsize=8, color=INK2, va="bottom")
ax.text(0.022, 0.04, "push removed entirely", fontsize=8, color=INK2, va="bottom")
ax.set_xscale("log"); ax.set_ylim(-0.05, 1.35)
ax.set_xlabel("size of push (RMS change per type number)")
ax.set_ylabel("fraction of the push left\nafter 200 noise-free steps")
ax.set_title("Push every cell in a random direction", loc="left", fontsize=10)
style(ax)

ax = fig.add_subplot(gs[1, 2:4]); label(ax, "C")
for lab, f, col in ORG:
    d = D[lab]
    tm = d["C_target_margin"]
    ch = np.abs(tm - tm[:1]).mean((2, 3))                            # (ages, runs)
    ax.plot(d["C_ages"], ch.mean(1), color=col, lw=2, marker="o", ms=3.5, label=lab)
    ax.fill_between(d["C_ages"], np.percentile(ch, 10, 1), np.percentile(ch, 90, 1), color=col, alpha=0.15, lw=0)
ax.set_xlabel("age (steps)")
ax.set_ylabel("mean change in the settled\norgan margin since age 60")
ax.set_title("How far the resting pattern has moved, by age", loc="left", fontsize=10)
style(ax)

# ---- D: maps of the control's resting pattern over one life ------------------------------------------
d = D[ORG[0][0]]
ages = list(d["C_ages"]); show = [60, 300, 700, 1500]; run = 0
tm, tt = d["C_target_margin"], d["C_target_types"]
for k, a in enumerate(show):
    i = ages.index(a)
    ax = fig.add_subplot(gD[0, k])
    ax.imshow(tt[i, run], cmap=TISSUE, vmin=0, vmax=2, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"age {a}", fontsize=9)
    if k == 0:
        ax.text(-0.16, 1.22, "D", transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")
        ax.text(0.0, 1.22, "Control organism, one noisy life: at each age the tissue is copied and run without noise; "
                "the pattern it settles to is shown", transform=ax.transAxes, fontsize=10, va="bottom")
        ax.set_ylabel("resting pattern\n(cell types)", fontsize=8.5)
    ax = fig.add_subplot(gD[1, k])
    im = ax.imshow(np.abs(tm[i, run] - tm[0, run]), cmap="Greys", vmin=0, vmax=4, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    if k == 0:
        ax.set_ylabel("change in organ\nmargin since age 60\n(every cell)", fontsize=8.5)
cax = ax.inset_axes([1.06, 0.0, 0.06, 1.0])
fig.colorbar(im, cax=cax).ax.tick_params(labelsize=7)

fig.savefig("map_territory.png", dpi=160, bbox_inches="tight")
print("wrote map_territory.png")
