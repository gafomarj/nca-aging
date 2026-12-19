"""Main comparison for the paper: 10 seeds per arm, with controls.

  python3 paper_stats.py          # evaluate any genome not yet cached, print the table, draw paper_main.png

Each genome is run 50 times for 1500 steps (test5.evaluate). Primary measure, over ALL genomes:
retention = mean score over steps 1400-1500 / mean score over steps 35-100 (1 = no aging).
Secondary: a genome counts as "solved" if its mean pattern score at t=35 is >= 250 of 256. Statistics are across genomes (the unit of replication),
with bootstrap 95% CIs and a permutation test against the control of the same state bound.
"""
import glob
import os
import subprocess
import sys

import numpy as np

SEEDS = range(30, 40)
ARMS = {  # label: (genome tag, state bound)
    "control":              ("_pre",              "hard"),
    "quiet channel":        ("_quiet",            "hard"),
    "noisy memory":         ("_mem0.02_mxi0.125", "hard"),
    "memory":               ("_mem0.02",          "hard"),
    "prepattern ref":       ("_refprepattern",    "hard"),
    "control (soft)":       ("_soft",             "soft"),
    "memory (soft)":        ("_soft_mem0.02",     "soft"),
}
COLOR = {"control": "#9c9c9c", "quiet channel": "#e34948", "noisy memory": "#84b9f3",
         "memory": "#257de0", "prepattern ref": "#f2a600",
         "control (soft)": "#9c9c9c", "memory (soft)": "#257de0"}
CACHE = "paper_cache"
SOLVED = 250
END = slice(1400, 1501)


def genomes(tag):
    return [(s, f"genome{tag}_s{s}.npz") for s in SEEDS if os.path.exists(f"genome{tag}_s{s}.npz")]


def evaluate_missing(nproc=12):
    os.makedirs(CACHE, exist_ok=True)
    todo = [(g, f"{CACHE}/{os.path.basename(g)}") for tag, _ in ARMS.values() for _, g in genomes(tag)]
    todo = [t for t in todo if not os.path.exists(t[1])]
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    for i in range(0, len(todo), nproc):
        ps = [subprocess.Popen([sys.executable, "test5.py", "eval", g, o], env=env,
                               stdout=subprocess.DEVNULL) for g, o in todo[i:i + nproc]]
        for p in ps:
            p.wait()


def smooth25(x):
    k = np.ones(25)
    return np.convolve(x, k, mode="same") / np.convolve(np.ones_like(x), k, mode="same")


def per_genome(path):
    d = np.load(path)
    sc = d["score_xi125"]                                   # (runs, T+1)
    organ = np.apply_along_axis(smooth25, 1, d["organ_xi125"]) >= 0.5
    early = sc[:, 35:101].mean()
    return dict(dev=sc[:, 35].mean(), final=sc[:, END].mean() / 256,
                retention=sc[:, END].mean() / early,
                organs=organ[:, -1].mean(), traj=smooth25(sc.mean(0)) / 256,
                regen=d["regen_xi125"][:, -1].mean() if "regen_xi125" in d.files else np.nan)


def boot_ci(x, rng, n=10000):
    if len(x) < 2:
        return (np.nan, np.nan)
    b = rng.choice(x, (n, len(x))).mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def perm_p(a, b, rng, n=20000):
    """two-sided permutation test on the difference of means"""
    a, b = np.asarray(a), np.asarray(b)
    obs = abs(a.mean() - b.mean()); pool = np.concatenate([a, b]); k = len(a)
    hits = sum(abs(p[:k].mean() - p[k:].mean()) >= obs for p in (rng.permutation(pool) for _ in range(n)))
    return (hits + 1) / (n + 1)


def collect():
    out = {}
    for lab, (tag, bound) in ARMS.items():
        rows = [(s, per_genome(f"{CACHE}/{os.path.basename(g)}")) for s, g in genomes(tag)
                if os.path.exists(f"{CACHE}/{os.path.basename(g)}")]
        out[lab] = rows
    return out


def table(res, file=None):
    rng = np.random.default_rng(0)
    ref = {"hard": "control", "soft": "control (soft)"}
    lines = [f"{'arm':16s} {'n':>3s} {'solved':>6s}  {'retention, all [95% CI]':>24s}  {'p vs ctrl':>9s}  "
             f"{'final/256 all':>13s}  {'final/256 solved':>16s}  {'organs@1500 all':>15s}"]
    for lab, rows in res.items():
        R = [r for _, r in rows]
        if not R:
            lines.append(f"{lab:16s}   0"); continue
        ret = np.array([r["retention"] for r in R])
        c = [r["retention"] for _, r in res[ref[ARMS[lab][1]]]]
        p = perm_p(ret, c, rng) if lab != ref[ARMS[lab][1]] and len(c) else np.nan
        lo, hi = boot_ci(ret, rng)
        sol = [r["final"] for r in R if r["dev"] >= SOLVED]
        lines.append(f"{lab:16s} {len(R):>3d} {len(sol):>6d}  {ret.mean():8.3f} [{lo:.3f}, {hi:.3f}]  {p:9.4f}  "
                     f"{np.mean([r['final'] for r in R]):13.3f}  {np.mean(sol) if sol else np.nan:16.3f}  "
                     f"{np.mean([r['organs'] for r in R]):15.2f}")
    print("\n".join(lines))
    if file:
        open(file, "w").write("\n".join(lines) + "\n")


def plot(res, out="paper_main.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"
    fig = plt.figure(figsize=(12, 7.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], hspace=0.42, wspace=0.28)
    rng = np.random.default_rng(0)

    def style(ax):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)

    for row, bound in enumerate(("hard", "soft")):
        ax = fig.add_subplot(gs[row, 0]); style(ax)
        for lab, rows in res.items():
            if ARMS[lab][1] != bound:
                continue
            sol = [r for _, r in rows]          # all genomes
            if not sol:
                continue
            T = np.stack([r["traj"] for r in sol])
            m = T.mean(0); t = np.arange(len(m))
            if len(sol) > 1:
                b = np.stack([T[rng.integers(0, len(sol), len(sol))].mean(0) for _ in range(1000)])
                ax.fill_between(t, *np.percentile(b, [2.5, 97.5], 0), color=COLOR[lab], alpha=0.18, lw=0)
            ax.plot(t, m, color=COLOR[lab], lw=2, label=f"{lab} (n={len(sol)})")
        ax.axvline(35, color=INK2, lw=0.8, ls=":")
        ax.set_xlim(0, 1500); ax.set_ylim(-0.05, 1.03)
        if bound == "soft":
            ax.text(1490, 0.42, "control never solves development under the soft bound\n"
                    "(stuck at face without organs), so its retention is not comparable",
                    ha="right", va="bottom", fontsize=8, color=INK2)
        ax.set_ylabel("pattern score / 256 (25-step avg.)", fontsize=9, color=INK)
        ax.set_title(("Hard clip at ±3 (paper's model)" if bound == "hard"
                      else "Soft bound (leak, no absorbing clip)"), fontsize=10, color=INK, loc="left")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8, loc="lower left")
        if row == 1:
            ax.set_xlabel("time step", fontsize=9, color=INK)

    ax = fig.add_subplot(gs[:, 1]); style(ax); ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID)
    labs = list(res)
    for i, lab in enumerate(labs):
        y = len(labs) - 1 - i
        for s, r in res[lab]:
            j = (s - 34.5) * 0.035
            solved = r["dev"] >= SOLVED
            ax.scatter(r["final"], y + j, s=46, color=COLOR[lab] if solved else "white",
                       edgecolor=COLOR[lab], lw=1.5, zorder=3)
        sol = [r["final"] for _, r in res[lab] if r["dev"] >= SOLVED]
        if sol:
            ax.plot([np.mean(sol)] * 2, [y - 0.3, y + 0.3], color=INK, lw=2, zorder=4)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs[::-1], fontsize=9, color=INK)
    lo = min(r["final"] for rows in res.values() for _, r in rows)
    ax.set_xlim(min(-0.05, lo - 0.05), 1.05); ax.set_xlabel("mean pattern score / 256, steps 1400–1500", fontsize=9, color=INK)
    ax.set_title("Each genome (filled: solved development;\nhollow: did not; bar: mean of solved)",
                 fontsize=10, color=INK, loc="left")
    fig.suptitle("Aging across 10 evolved genomes per arm (ξ = 0.125, 50 lifetimes each)",
                 fontsize=12, color=INK, x=0.06, ha="left")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    evaluate_missing()
    res = collect()
    table(res, "paper_table.txt")
    plot(res)
