"""Does a joint drift of 'self' (state) and 'goal' (memory) get corrected?

Grow each genome to an adult (t = 300 at xi = 0.125; controls only to t = 100 so their organs still exist),
then lower the organ-type value of every organ cell by delta, in the state AND, for memory genomes, in the
memory, so that self and goal stay equal. Relax 300 steps without noise and measure how much of the shift
is undone:  restored = (margin after relax - margin right after shift) / delta   (1 = fully corrected,
0 = the shifted state is simply accepted, i.e. neutral drift).

  python3 jointdrift.py          -> table + jointdrift.png
"""
import os
import subprocess
import sys

import numpy as np

DELTAS = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
GENOMES = {"control": [f"genome_pre_s{s}.npz" for s in (32, 34, 35, 37, 39)],
           "memory": [f"genome_mem0.02_s{s}.npz" for s in range(30, 35)],
           "noisy memory": [f"genome_mem0.02_mxi0.125_s{s}.npz" for s in range(30, 35)]}
CACHE = "paper_cache"
N = 20                                   # adults per genome (independent noisy histories)


def evaluate(path, out):
    d = np.load(path)
    os.environ["NCA_REF"] = str(d["ref"]) if "ref" in d.files else "none"
    if "mem_eps" in d.files:
        os.environ["NCA_MEM_EPS"] = str(float(d["mem_eps"]))
    import nca_aging as m
    nca = m.NCA(d["G"][None]); nca.reset(batch=N)
    rng = np.random.default_rng(3)
    t_adult = 300 if m.REF == "memory" else 100
    for _ in range(t_adult):
        nca.step(rng)
    org = m.TARGET == 2
    margin = lambda c: (c[..., 2] - np.maximum(c[..., 0], c[..., 1]))[:, org].mean(-1)   # per adult
    D = np.array([0.0] + DELTAS)
    big = m.NCA(d["G"][None]); big.reset(batch=N * len(D))
    big.c = np.concatenate([nca.c] * len(D)).copy()
    big.r = np.concatenate([nca.r] * len(D)).copy()
    shift = np.repeat(D, N)[:, None]
    big.c[:, org, 2] -= shift
    if m.REF == "memory":
        big.mem = np.concatenate([nca.mem] * len(D)).copy()
        big.mem[:, org, 2] -= shift
    start = margin(big.c).reshape(len(D), N)
    acc = 0
    for i in range(300):
        big.step(rng, xi=0.0)
        if i >= 288:
            acc = acc + margin(big.c) / 12
    after = acc.reshape(len(D), N)
    organs_kept = (m.cell_types(big.c)[:, org] == 2).mean(-1).reshape(len(D), N)
    np.savez(out, D=D, start=start, after=after, kept=organs_kept)
    print("done", path)


def main():
    os.makedirs(CACHE, exist_ok=True)
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    jobs = [(g, f"{CACHE}/jointdrift_{g}") for gs in GENOMES.values() for g in gs if os.path.exists(g)]
    ps = [subprocess.Popen([sys.executable, __file__, "eval", g, o], env=env, stdout=subprocess.DEVNULL)
          for g, o in jobs if not os.path.exists(o)]
    for p in ps:
        p.wait()
    res = {}
    print(f"{'arm':14s} " + " ".join(f"δ={x:<5g}" for x in DELTAS))
    for lab, gs in GENOMES.items():
        R = [np.load(f"{CACHE}/jointdrift_{g}") for g in gs if os.path.exists(f"{CACHE}/jointdrift_{g}")]
        rest, kept = [], []
        for r in R:
            base = r["after"][0]                                      # relaxed margin with no shift
            # fraction of the shift undone: 1 if the margin returns to the unshifted relaxed value
            rest.append([np.median((r["after"][i] - (base - x)) / x) for i, x in enumerate(r["D"]) if x > 0])
            kept.append(r["kept"][1:].mean(1))
        res[lab] = (np.array(rest), np.array(kept))
        print(f"{lab:14s} " + " ".join(f"{v:7.2f}" for v in np.mean(rest, 0)) + "   (fraction of shift undone)")
        print(f"{'':14s} " + " ".join(f"{v:7.2f}" for v in np.mean(kept, 0)) + "   (organ cells still organ)")
    plot(res)


def plot(res, out="jointdrift.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"
    col = {"control": "#9c9c9c", "memory": "#257de0", "noisy memory": "#84b9f3"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for k, (ax, title) in enumerate(zip(axes, ["Fraction of the shift undone without noise\n"
                                               "(1 = corrected; 0 = shifted state accepted as the new goal)",
                                               "Organ cells still organ-type after relaxing"])):
        for lab, arrs in res.items():
            Y = arrs[k]
            for y in Y:
                ax.plot(DELTAS, y, color=col[lab], alpha=0.3, lw=1)
            ax.plot(DELTAS, Y.mean(0), color=col[lab], lw=2.2, marker="o", ms=5, label=f"{lab} (n={len(Y)})")
        ax.set_xlabel("joint shift δ of state and memory (organ-type value)", fontsize=9, color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color=GRID); ax.set_axisbelow(True); ax.tick_params(colors=INK2, labelsize=8)
    axes[0].axhline(0, color=INK2, lw=0.8)
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        evaluate(sys.argv[2], sys.argv[3])
    else:
        main()
