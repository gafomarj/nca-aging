"""Does error correction fade once the goal is reached?

For each genome, 20 noisy histories are run to time t0. At t0 each history is copied into a twin pair; in one
twin every target-organ cell's organ-type value is lowered by delta (and its memory too, for memory genomes,
so self and goal move together). Both twins then continue WITHOUT noise for tau steps, and we measure how much
of the nudge is still there:  persist = (margin_unnudged - margin_nudged) / delta   (1 = kept, 0 = corrected).
Averaged over one 12-step adult cycle at the end.

  python3 goalreach.py   -> table + goalreach.png
"""
import os, subprocess, sys
import numpy as np

T0 = [2, 5, 10, 15, 20, 25, 30, 35, 50, 100, 200, 400]
DELTA, TAU, N = 0.5, 100, 20
GENOMES = {"control": [f"genome_pre_s{s}.npz" for s in (32, 34, 35, 37, 39)],
           "memory": [f"genome_mem0.02_s{s}.npz" for s in range(30, 35)]}
CACHE = "paper_cache"


def evaluate(path, out):
    d = np.load(path)
    os.environ["NCA_REF"] = str(d["ref"]) if "ref" in d.files else "none"
    if "mem_eps" in d.files:
        os.environ["NCA_MEM_EPS"] = str(float(d["mem_eps"]))
    import nca_aging as m
    org = m.TARGET == 2
    margin = lambda c: (c[..., 2] - np.maximum(c[..., 0], c[..., 1]))[:, org].mean(-1)
    rng = np.random.default_rng(9)
    nca = m.NCA(d["G"][None]); nca.reset(batch=N)
    persist = []
    t = 0
    for t0 in T0:
        while t < t0:
            nca.step(rng); t += 1
        tw = m.NCA(d["G"][None]); tw.reset(batch=2 * N)
        tw.c = np.concatenate([nca.c, nca.c]).copy(); tw.r = np.concatenate([nca.r, nca.r]).copy()
        tw.c[N:, org, 2] -= DELTA
        if m.REF == "memory":
            tw.mem = np.concatenate([nca.mem, nca.mem]).copy(); tw.mem[N:, org, 2] -= DELTA
        acc = 0
        for i in range(TAU):
            tw.step(rng, xi=0.0)
            if i >= TAU - 12:
                acc = acc + margin(tw.c) / 12
        persist.append(np.median((acc[:N] - acc[N:]) / DELTA))
    np.savez(out, T0=np.array(T0), persist=np.array(persist))
    print("done", path)


def main():
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    jobs = [(g, f"{CACHE}/goalreach_{g}") for gs in GENOMES.values() for g in gs]
    ps = [subprocess.Popen([sys.executable, __file__, "eval", g, o], env=env, stdout=subprocess.DEVNULL)
          for g, o in jobs if not os.path.exists(o)]
    for p in ps:
        p.wait()
    print("fraction of a 0.5 nudge still present 100 noise-free steps later (1 = kept, 0 = corrected)")
    print(f"{'nudged at t =':22s}" + "".join(f"{t:>6d}" for t in T0))
    res = {}
    for lab, gs in GENOMES.items():
        P = np.array([np.load(f"{CACHE}/goalreach_{g}")["persist"] for g in gs])
        res[lab] = P
        for g, p in zip(gs, P):
            print(f"{lab + ' ' + g.split('_')[-1][:-4]:22s}" + "".join(f"{v:6.2f}" for v in p))
    plot(res)


def plot(res, out="goalreach.png"):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"
    col = {"control": "#9c9c9c", "memory": "#257de0"}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for lab, P in res.items():
        for p in P:
            ax.plot(T0, p, color=col[lab], alpha=0.3, lw=1)
        ax.plot(T0, np.median(P, 0), color=col[lab], lw=2.4, marker="o", ms=5, label=f"{lab} (median of {len(P)})")
    ax.axvline(35, color=INK2, lw=0.8, ls=":"); ax.text(36, 1.12, "selection\nends (t=35)", fontsize=8, color=INK2, va="top")
    ax.axhline(0, color=INK2, lw=0.8); ax.set_xscale("log"); ax.set_xticks(T0); ax.set_xticklabels(T0)
    ax.set_xlabel("time of the nudge (log scale)", fontsize=9, color=INK)
    ax.set_ylabel("fraction of nudge kept after 100 steps", fontsize=9, color=INK)
    ax.set_title("Is a small deviation corrected? (organ value lowered by 0.5; then no noise)\n"
                 "0 = corrected, 1 = accepted as the new state", fontsize=10, color=INK, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True); ax.tick_params(colors=INK2, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight"); print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        evaluate(sys.argv[2], sys.argv[3])
    else:
        main()
