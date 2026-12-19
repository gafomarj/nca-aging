"""
Regeneration training: does selecting for regrowth (an organ erased at t in [10,20], scored at t=35)
produce tissue that is both stable AND able to rebuild a missing organ later in life?

Damage at test time always erases state + memory (if any) + recurrent memory of the target cells.

  python3 regen.py eval <genome.npz> <out.npz>
  python3 regen.py              # evaluate all (cached), print table, write regen.png
"""
import os
import sys
import subprocess
import numpy as np

ARMS = [("no memory", "genome_pre_s{s}.npz", "genome_regen_none_s{s}.npz"),
        ("memory ε=0.02", "genome_mem0.02_s{s}.npz", "genome_regen_mem_s{s}.npz"),
        ("memory ε=0.02, ξm=0.3", "genome_mem0.02_mxi0.3_s{s}.npz", "genome_regen_mem_mxi0.3_s{s}.npz")]
SEEDS = (30, 31)
N_RUNS, T = 50, 1500
TESTS = [("none", None, None), ("left eye", "left eye", 200), ("right eye", "right eye", 200),
         ("mouth", "mouth", 200), ("left eye late", "left eye", 1000), ("ectopic", "ectopic", 200)]


def evaluate(path, out):
    d = np.load(path)
    os.environ["NCA_REF"] = str(d["ref"]) if "ref" in d.files else "none"
    for key, env in (("mem_eps", "NCA_MEM_EPS"), ("mem_xi", "NCA_MEM_XI")):
        if key in d.files:
            os.environ[env] = str(float(d[key]))
    os.environ["NCA_REGEN"] = "0"
    import nca_aging as m
    G = d["G"]
    patch = np.zeros_like(m.TARGET, bool); patch[7:9, 6:8] = True
    face_s, organ_s = m.PREPATTERN[m.TARGET == 1][0], m.PREPATTERN[m.TARGET == 2][0]
    res = {}
    for name, what, t_hit in TESTS:
        rng = np.random.default_rng(21)
        nca = m.NCA(G[None]); nca.reset(batch=N_RUNS)
        cells = None if what is None else (patch if what == "ectopic" else m.ORGANS[what])
        val = organ_s if what == "ectopic" else face_s
        score = np.zeros(T + 1); target = np.zeros(T + 1)
        for t in range(T + 1):
            if t > 0:
                nca.step(rng)
            if t_hit is not None and t == t_hit:
                nca.c[:, cells] = val; nca.r[:, cells] = 0
                if m.REF == "memory":
                    nca.mem[:, cells] = val
            g = m.cell_types(nca.c)
            score[t] = m.pattern_score(g).mean()
            if cells is not None:
                target[t] = (g[:, cells] == m.TARGET[cells]).mean()
        res[f"score_{name}"] = score
        res[f"target_{name}"] = target
    np.savez(out, **res)
    print("done", path)


def cache(path):
    return "regen_" + os.path.basename(path)


def main():
    jobs = [(a, f.format(s=s)) for a in ARMS for f in a[1:] for s in SEEDS]
    paths = [p for _, p in jobs if os.path.exists(p)]
    procs = [subprocess.Popen([sys.executable, __file__, "eval", p, cache(p)])
             for p in paths if not os.path.exists(cache(p))]
    for pr in procs:
        pr.wait()
    R = {p: dict(np.load(cache(p))) for p in paths}
    end = lambda x: x[-12:].mean()
    after = lambda x, t0, dt: x[t0 + dt - 6:t0 + dt + 6].mean()

    metrics = [("stability (score/256, t=1500)", lambda r: max(end(r["score_none"]), 0) / 256),
               ("eye regrown 35 steps after erasure (t=200)", lambda r: after(r["target_left eye"], 200, 35)),
               ("eye regrown by t=1500 (erased t=200)", lambda r: end(r["target_left eye"])),
               ("mouth regrown by t=1500 (erased t=200)", lambda r: end(r["target_mouth"])),
               ("eye regrown by t=1500 (erased LATE, t=1000)", lambda r: end(r["target_left eye late"])),
               ("ectopic patch cleared by t=1500", lambda r: end(r["target_ectopic"]))]
    print("%-24s %-6s %-5s" % ("arm", "train", "seed") + "".join("%10s" % f"m{i+1}" for i in range(len(metrics))))
    for i, (lab, _) in enumerate(metrics):
        print(f"   m{i+1} = {lab}")
    table = {}
    for arm, f_old, f_new in ARMS:
        for kind, f in (("old", f_old), ("regen", f_new)):
            for s in SEEDS:
                p = f.format(s=s)
                if p in R:
                    vals = [fn(R[p]) for _, fn in metrics]
                    table[(arm, kind, s)] = vals
                    print("%-24s %-6s %-5s" % (arm, kind, s) + "".join("%10.2f" % v for v in vals))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    INK2, GRID = "#6b6b6b", "#e6e6e6"
    COL = {"old": "#9c9c9c", "regen": "#257de0"}
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.6))
    for ax, (j, (lab, _)) in zip(axs.ravel(), enumerate(metrics)):
        for a, (arm, _, _) in enumerate(ARMS):
            for k, kind in enumerate(("old", "regen")):
                vals = [table[(arm, kind, s)][j] for s in SEEDS if (arm, kind, s) in table]
                if not vals:
                    continue
                x = a + (k - 0.5) * 0.36
                ax.bar(x, np.mean(vals), width=0.32, color=COL[kind], edgecolor="white", linewidth=2)
                ax.plot([x] * len(vals), vals, "o", color="#1f1f1f", ms=3.5, zorder=3)
        ax.set_xticks(range(len(ARMS))); ax.set_xticklabels([a[0] for a in ARMS], fontsize=8)
        ax.set_ylim(0, 1.05); ax.set_title(lab, loc="left", fontsize=9.5)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.legend(handles=[Patch(color=COL["old"], label="trained without damage (earlier genomes)"),
                        Patch(color=COL["regen"], label="trained with regeneration (organ erased at t∈[10,20])"),
                        plt.Line2D([], [], color="#1f1f1f", marker="o", ls="", ms=4, label="individual seeds")],
               loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Regeneration training: stability vs regrowth (ξ = 0.125, 50 runs; damage erases state + memory)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig("regen.png", dpi=150)
    print("wrote regen.png")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        evaluate(sys.argv[2], sys.argv[3])
    else:
        main()
