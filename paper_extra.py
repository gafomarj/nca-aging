"""Remaining analyses for the paper (run after paper_stats.py; reuses its cache).

  python3 paper_extra.py

(a) R2 across the 10 control genomes: aging stops without noise; organ lifetime at xi = 0.125 vs 0.2 (T*xi^2).
(b) R6 trade-off across 10 memory and 10 noisy-memory genomes (tradeoff.py at test time): stability vs.
    eye regrowth vs. ectopic-patch removal after state+memory damage.
(c) R7 graded protection: retention vs. the memory noise xi_m used during evolution (5 seeds each).
(d) the soft-bound control trained 3000 generations, and the no-head-start arms (3000 generations).
Writes paper_extra.txt and paper_tradeoff.png, paper_graded.png.
"""
import os
import subprocess
import sys

import numpy as np

import paper_stats as ps

CACHE = ps.CACHE
OUT = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.append(s)


def run_parallel(cmds, nproc=12):
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    for i in range(0, len(cmds), nproc):
        ps_ = [subprocess.Popen(c, env=env, stdout=subprocess.DEVNULL) for c in cmds[i:i + nproc]]
        for p in ps_:
            p.wait()


def eval5(genomes):
    cmds = [[sys.executable, "test5.py", "eval", g, f"{CACHE}/{g}"] for g in genomes
            if os.path.exists(g) and not os.path.exists(f"{CACHE}/{g}")]
    run_parallel(cmds)


def survival(organ):
    sm = np.apply_along_axis(ps.smooth25, 1, organ) >= 0.5
    return sm.mean(axis=(0, 2))


def median_life(organ):
    s = survival(organ)
    below = np.flatnonzero(s[35:] < 0.5 * s[35])
    return np.nan if len(below) == 0 else float(below[0])


# ----------------------------------------------------------------------------- (a)
def part_a():
    say("\n(a) Control genomes: noise dependence (organs present at t=1500; median organ lifetime after t=35)")
    say(f"{'genome':18s} {'dev':>4s} {'organs ξ=0':>10s} {'ξ=0.125':>8s} {'ξ=0.2':>8s} {'T·ξ² (0.125)':>13s} {'T·ξ² (0.2)':>11s}")
    for s in ps.SEEDS:
        f = f"{CACHE}/genome_pre_s{s}.npz"
        if not os.path.exists(f):
            continue
        d = np.load(f)
        dev = d["score_xi125"][:, 35].mean()
        o0 = survival(d["organ_xi000"])[-1]
        l1, l2 = median_life(d["organ_xi125"]), median_life(d["organ_xi200"])
        say(f"genome_pre_s{s:<7d} {dev:4.0f} {o0:10.2f} {l1:8.0f} {l2:8.0f} {l1 * 0.125**2:13.2f} {l2 * 0.2**2:11.2f}")


# ----------------------------------------------------------------------------- (b)
TRADE = {"memory": "_mem0.02", "noisy memory": "_mem0.02_mxi0.125"}


def part_b():
    import tradeoff as tr
    cmds = []
    for lab, tag in TRADE.items():
        for s in ps.SEEDS:
            g = f"genome{tag}_s{s}.npz"; o = f"{CACHE}/tradeoff_{g}"
            if os.path.exists(g) and not os.path.exists(o):
                cmds.append([sys.executable, "tradeoff.py", "eval", g, o])
    run_parallel(cmds)
    end = lambda x: x[-12:].mean()
    say("\n(b) Trade-off, 10 genomes per arm: damage to state AND memory at t=200; values at t=1500")
    say(f"{'arm':14s} {'ξm (test)':>9s} {'stable':>7s} {'eye regrows':>11s} {'ectopic gone':>12s} {'genomes stable & regrow':>24s}")
    res = {}
    for lab, tag in TRADE.items():
        R = [dict(np.load(f"{CACHE}/tradeoff_genome{tag}_s{s}.npz")) for s in ps.SEEDS
             if os.path.exists(f"{CACHE}/tradeoff_genome{tag}_s{s}.npz")]
        res[lab] = R
        for x in tr.XI_M:
            k = f"{x}"
            st = np.array([end(r[f"score_{k}"]) / 256 for r in R])
            ey = np.array([end(r[f"eye_{k}"]) for r in R])
            ec = np.array([end(r[f"patch_{k}"]) for r in R])
            both = int(np.sum((st >= 0.95) & (ey >= 0.5)))
            say(f"{lab:14s} {x:9.2f} {st.mean():7.2f} {ey.mean():11.2f} {ec.mean():12.2f} {both:>14d}/{len(R)}")
    plot_b(res, tr.XI_M)


def plot_b(res, XI_M, out="paper_tradeoff.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"
    end = lambda x: x[-12:].mean()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    xs = np.arange(len(XI_M))
    metr = [("Stability (no damage): score/256", lambda r, k: end(r[f"score_{k}"]) / 256),
            ("Erased eye (state+memory) regrown", lambda r, k: end(r[f"eye_{k}"])),
            ("Ectopic organ patch (state+memory) removed", lambda r, k: end(r[f"patch_{k}"]))]
    col = {"memory": "#257de0", "noisy memory": "#84b9f3"}
    for ax, (title, f) in zip(axes, metr):
        for j, (lab, R) in enumerate(res.items()):
            Y = np.array([[f(r, f"{x}") for x in XI_M] for r in R])
            off = (j - 0.5) * 0.12
            for y in Y:
                ax.plot(xs + off, y, color=col[lab], alpha=0.25, lw=1)
            ax.plot(xs + off, Y.mean(0), color=col[lab], lw=2.2, marker="o", ms=6, label=f"{lab} (n={len(R)})")
        ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in XI_M], fontsize=8, color=INK2)
        ax.set_xlabel("memory noise ξm added at test time", fontsize=9, color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color=GRID); ax.set_axisbelow(True); ax.tick_params(colors=INK2, labelsize=8)
        ax.set_ylim(-0.2, 1.05)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Stability vs. correctability across 10 memory genomes per arm (thin: genomes; thick: mean)",
                 fontsize=11, color=INK, x=0.06, ha="left")
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight")
    say("wrote", out)


# ----------------------------------------------------------------------------- (c) + (d)
GRADED = [(0.0, "_mem0.02"), (0.125, "_mem0.02_mxi0.125"), (0.25, "_mem0.02_mxi0.25"),
          (0.5, "_mem0.02_mxi0.5"), (1.0, "_mem0.02_mxi1.0"), (2.0, "_mem0.02_mxi2.0")]
GRADED_SEEDS = range(30, 35)
OTHER = {"control (soft, 3000 gens)": ("_soft3k", range(30, 40)),
         "control, no head start (3000 gens)": ("_nohs3k", range(30, 35)),
         "memory, no head start (3000 gens)": ("_nohs3k_mem0.02", range(30, 35))}


def row(tag, seeds):
    R = [ps.per_genome(f"{CACHE}/genome{tag}_s{s}.npz") for s in seeds
         if os.path.exists(f"{CACHE}/genome{tag}_s{s}.npz")]
    return R


def part_cd():
    eval5([f"genome{t}_s{s}.npz" for _, t in GRADED for s in GRADED_SEEDS]
          + [f"genome{t}_s{s}.npz" for t, seeds in OTHER.values() for s in seeds])
    rng = np.random.default_rng(0)
    ctrl = row("_pre", GRADED_SEEDS)
    say("\n(c) Graded protection: memory noise during evolution and lifetime (ε = 0.02, seeds 30–34)")
    say(f"{'ξm':>6s} {'n':>3s} {'solved':>6s} {'retention [95% CI]':>24s} {'organs@1500':>11s}")
    pts = []
    for x, tag in GRADED:
        R = row(tag, GRADED_SEEDS)
        if not R:
            continue
        ret = np.array([r["retention"] for r in R]); lo, hi = ps.boot_ci(ret, rng)
        sol = sum(r["dev"] >= ps.SOLVED for r in R)
        say(f"{x:6.3f} {len(R):3d} {sol:6d} {ret.mean():8.3f} [{lo:.3f}, {hi:.3f}] {np.mean([r['organs'] for r in R]):11.2f}")
        pts.append((x, R))
    say("\n(d) Other arms")
    say(f"{'arm':36s} {'n':>3s} {'solved':>6s} {'dev score':>9s} {'retention':>9s} {'final/256':>9s} {'organs@1500':>11s}")
    for lab, (tag, seeds) in OTHER.items():
        R = row(tag, seeds)
        if not R:
            say(f"{lab:36s}   0"); continue
        say(f"{lab:36s} {len(R):3d} {sum(r['dev'] >= ps.SOLVED for r in R):6d} "
            f"{np.mean([r['dev'] for r in R]):9.1f} {np.mean([r['retention'] for r in R]):9.3f} "
            f"{np.mean([r['final'] for r in R]):9.3f} {np.mean([r['organs'] for r in R]):11.2f}")
    plot_c(pts, ctrl)


def plot_c(pts, ctrl, out="paper_graded.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(7, 4.2))
    xs = np.arange(len(pts))
    for i, (x, R) in enumerate(pts):
        for j, r in enumerate(R):
            solved = r["dev"] >= ps.SOLVED
            ax.scatter(i + (j - 2) * 0.06, r["retention"], s=40, color="#257de0" if solved else "white",
                       edgecolor="#257de0", lw=1.5, zorder=3)
        sol = [r["retention"] for r in R if r["dev"] >= ps.SOLVED]
        if sol:   # average only over organisms that built the full pattern
            ax.plot([i - 0.25, i + 0.25], [np.mean(sol)] * 2, color=INK, lw=2, zorder=4)
        ax.text(i, 0.3, f"solved\n{len(sol)}/{len(R)}", ha="center", va="bottom", fontsize=8, color=INK2)
    if ctrl:
        c = np.mean([r["retention"] for r in ctrl if r["dev"] >= ps.SOLVED])
        ax.axhline(c, color="#9c9c9c", lw=1.5, ls="--")
        ax.text(-0.45, c - 0.015, "no memory (same seeds, solved only)", ha="left", va="top", fontsize=8, color=INK2)
    ax.set_xticks(xs); ax.set_xticklabels([f"{x:g}" for x, _ in pts], fontsize=9, color=INK2)
    ax.set_xlabel("memory noise ξm during evolution and lifetime", fontsize=9, color=INK)
    ax.set_ylabel("retention (score 1400–1500 / 35–100)", fontsize=9, color=INK)
    ax.set_ylim(0.25, 1.04)
    ax.set_title("Filled: solved development; hollow: did not (no organs, so little to lose).\n"
                 "Bar: mean over organisms that solved development",
                 fontsize=10, color=INK, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True); ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight")
    say("wrote", out)


if __name__ == "__main__":
    part_a()
    part_b()
    part_cd()
    open("paper_extra.txt", "w").write("\n".join(OUT) + "\n")
