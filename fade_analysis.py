"""Fading external signal: does correction disappear when the outside goal disappears?

Organisms: blank egg (not evolved); every cell sees the target as an outside signal at full strength until
step 15, fading linearly to zero at step 25. Scored at step 25 + L (L = 0, 10, 30, 90), i.e. L steps after
the signal is gone. Variant L30_quiet adds a noise-free fifth state number.

For each organism (own process, settings read from the genome file):
  life:  50 lives x 1500 steps at noise 0.125: score per step, organ cells still organ per step, snapshots.
  nudge: at step t0, every organ cell's organ number is lowered by 0.5 in one copy of the organism; both
         copies continue WITHOUT noise for 100 steps (the outside signal keeps its normal schedule);
         persist = (margin without nudge - margin with nudge) / 0.5   (1 = kept, 0 = corrected).

  python3 fade_analysis.py   -> fade_table.txt, paper/fig_fade.png, paper/fig_snap_fade.png
"""
import os
import subprocess
import sys

import numpy as np

ARMS = {"L = 0": "_fade_L0", "L = 10": "_fade_L10", "L = 30": "_fade_L30", "L = 90": "_fade_L90",
        "L = 30, quiet number": "_fade_L30_quiet"}
SEEDS = range(30, 35)
CACHE = "paper_cache"
T, N = 1500, 50
SNAPS = [0, 10, 20, 25, 55, 115, 250, 500, 1500]
T0 = [2, 5, 10, 15, 20, 25, 30, 40, 60, 100, 200, 400]
DELTA, TAU = 0.5, 100


def setup(d):
    os.environ["NCA_REF"] = str(d["ref"])
    for k, env in (("t_dev", "NCA_TDEV"), ("fade0", "NCA_FADE0"), ("fade1", "NCA_FADE1")):
        os.environ[env] = str(int(d[k]))
    for k, env in (("quiet", "NCA_QUIET"), ("blank", "NCA_BLANK")):
        os.environ[env] = "1" if bool(d[k]) else "0"


def evaluate(path, out):
    d = np.load(path); setup(d)
    import nca_aging as m
    org = m.TARGET == 2
    margin = lambda c: (c[..., 2] - np.maximum(c[..., 0], c[..., 1]))[:, org].mean(-1)
    rng = np.random.default_rng(123)
    nca = m.NCA(d["G"][None]); nca.reset(batch=N)
    score = np.zeros((N, T + 1)); organ = np.zeros((N, T + 1)); snaps = {}
    persist = {}
    for t in range(T + 1):
        if t > 0:
            nca.step(rng)
        g = m.cell_types(nca.c)
        score[:, t] = m.pattern_score(g)
        organ[:, t] = (g[:, org] == 2).mean(1)
        if t in SNAPS:
            snaps[t] = g.copy()
        if t in T0:                                   # nudge test from the current (noisy) state
            tw = m.NCA(d["G"][None]); tw.reset(batch=2 * N)
            tw.c = np.concatenate([nca.c, nca.c]).copy(); tw.r = np.concatenate([nca.r, nca.r]).copy()
            tw.t = nca.t                              # keep the outside signal on its schedule
            tw.c[N:, org, 2] -= DELTA
            acc = 0
            for i in range(TAU):
                tw.step(rng, xi=0.0)
                if i >= TAU - 12:
                    acc = acc + margin(tw.c) / 12
            persist[t] = np.median((acc[:N] - acc[N:]) / DELTA)
    np.savez(out, score=score, organ=organ, t_dev=int(d["t_dev"]),
             persist=np.array([persist[t] for t in T0]), **{f"g{t}": snaps[t] for t in SNAPS})
    print("done", path)


def smooth(x, w=25):
    k = np.ones(w)
    return np.convolve(x, k, "same") / np.convolve(np.ones_like(x), k, "same")


def main():
    os.makedirs(CACHE, exist_ok=True)
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    jobs = [(f"genome{tag}_s{s}.npz", f"{CACHE}/fade_{tag}_s{s}.npz") for tag in ARMS.values() for s in SEEDS]
    jobs = [(g, o) for g, o in jobs if os.path.exists(g) and not os.path.exists(o)]
    for i in range(0, len(jobs), 12):
        ps = [subprocess.Popen([sys.executable, __file__, "eval", g, o], env=env, stdout=subprocess.DEVNULL)
              for g, o in jobs[i:i + 12]]
        for p in ps:
            p.wait()
    R = {lab: [np.load(f"{CACHE}/fade_{tag}_s{s}.npz") for s in SEEDS
               if os.path.exists(f"{CACHE}/fade_{tag}_s{s}.npz")] for lab, tag in ARMS.items()}
    lines = []
    say = lambda x: (print(x), lines.append(x))
    say(f"{'arm':22s} {'solved@sel':>10s} {'score@25':>9s} {'score@sel':>9s} {'score@250':>9s} {'score@1500':>10s} "
        f"{'organ life after fade (median steps)':>36s}")
    for lab, rs in R.items():
        sel = int(rs[0]["t_dev"])
        sc = np.array([r["score"].mean(0) for r in rs])
        solved = sum(r["score"][:, sel].mean() >= 250 * 256 / 256 for r in rs)
        lives = []
        for r in rs:
            surv = (np.apply_along_axis(smooth, 1, r["organ"]) >= 0.5).mean(0)
            below = np.flatnonzero(surv[25:] < 0.5 * surv[25])
            lives.append(below[0] if len(below) else np.inf)
        say(f"{lab:22s} {solved:>6d}/{len(rs):<3d} {sc[:, 25].mean():9.1f} {sc[:, sel].mean():9.1f} "
            f"{sc[:, 250].mean():9.1f} {sc[:, -100:].mean():10.1f}   {np.median(lives):>10}  per organism: "
            + ", ".join("∞" if not np.isfinite(x) else str(int(x)) for x in lives))
    say("\nNudge test: fraction of a 0.5 nudge to organ cells kept after 100 noise-free steps (median over organisms)")
    say(f"{'nudged at t =':22s}" + "".join(f"{t:>6d}" for t in T0))
    for lab, rs in R.items():
        P = np.array([r["persist"] for r in rs])
        say(f"{lab:22s}" + "".join(f"{v:6.2f}" for v in np.median(P, 0)))
    open("fade_table.txt", "w").write("\n".join(lines) + "\n")
    plot(R)


def plot(R, out="paper/fig_fade.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"
    col = {"L = 0": "#cfe3fa", "L = 10": "#84b9f3", "L = 30": "#257de0", "L = 90": "#0e3d7e",
           "L = 30, quiet number": "#e34948"}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    for ax in axes:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(color=GRID); ax.set_axisbelow(True); ax.tick_params(colors=INK2, labelsize=8)
        ax.axvspan(15, 25, color="#f2a600", alpha=0.15, lw=0)
    ax = axes[0]
    for lab, rs in R.items():
        y = np.mean([smooth(r["score"].mean(0)) for r in rs], 0) / 256
        ax.plot(np.arange(len(y)) + 1, y, color=col[lab], lw=2, label=lab)
    ax.set_xscale("log"); ax.set_xlim(1, 1501); ax.set_ylim(-0.3, 1.03)
    ax.set_xlabel("time step (log scale)", fontsize=9, color=INK); ax.set_ylabel("score / 256", fontsize=9, color=INK)
    ax.set_title("Average score (5 organisms × 50 lives per arm)\nshaded: outside signal fading out", fontsize=10,
                 color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax = axes[1]
    for lab, rs in R.items():
        P = np.array([r["persist"] for r in rs])
        ax.plot(T0, np.median(P, 0), color=col[lab], lw=2, marker="o", ms=4, label=lab)
    ax.set_xscale("log"); ax.set_xticks(T0); ax.set_xticklabels(T0, fontsize=7)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("time of the nudge (log scale)", fontsize=9, color=INK)
    ax.set_ylabel("fraction of nudge kept", fontsize=9, color=INK)
    ax.set_title("Nudge test: organ number lowered by 0.5, then no noise for 100 steps\n"
                 "(0 = corrected, 1 = kept; median over organisms)", fontsize=10, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(out, dpi=200, bbox_inches="tight"); print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        evaluate(sys.argv[2], sys.argv[3])
    else:
        main()
