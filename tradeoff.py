"""
Stability vs correctability trade-off: add noise to the cells' memory (mem <- mem + eps*(c-mem) + xi_m*N(0,1))
and measure, for each memory noise level xi_m:

  stability       no damage; fraction of organs present at t = 1500, and score at t = 1500
  eye regrowth    left eye erased at t = 200 in BOTH state and memory; eye present at t = 1500?
  ectopic cleared 2x2 cheek patch set to organ type in BOTH state and memory at t = 200; gone by t = 1500?

  python3 tradeoff.py eval <genome.npz> <out.npz>     # one genome, all xi_m (test-time noise)
  python3 tradeoff.py                                 # all memory genomes (cached) + tradeoff.png
"""
import os
import sys
import glob
import subprocess
import numpy as np

XI_M = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]
N_RUNS, T, T_HIT = 50, 1500, 200
GENOMES = {
    **{f"ε={e} s{s}": f"genome_mem{e}_s{s}.npz" for e in ("0.1", "0.02", "0.005") for s in (30, 31)},
    **{f"ε=0.02 corrupt-start s{s}": f"genome_mem0.02_p0.1_s{s}.npz" for s in (40, 41)},
    **{f"ε=0.02 trained ξm={x} s{s}": f"genome_mem0.02_mxi{x}_s{s}.npz" for x in ("0.03", "0.1", "0.3") for s in (30, 31)},
}


def evaluate(path, out):
    d = np.load(path)
    os.environ["NCA_REF"] = "memory"
    os.environ["NCA_MEM_EPS"] = str(float(d["mem_eps"]))
    start_p = float(d["start_p"]) if "start_p" in d.files and np.isfinite(d["start_p"]) else None
    import nca_aging as m
    G = d["G"]
    eye = m.ORGANS["left eye"]
    patch = np.zeros_like(eye); patch[7:9, 6:8] = True
    face_s, organ_s = m.PREPATTERN[m.TARGET == 1][0], m.PREPATTERN[m.TARGET == 2][0]

    def run(xi_m, kind, seed=11):
        rng = np.random.default_rng(seed)
        nca = m.NCA(G[None]); nca.reset(batch=N_RUNS)
        if start_p is not None:
            nca.set_state(m.corrupted_start(N_RUNS, start_p, rng))
        nca.mem_xi = xi_m
        eye_t = np.zeros(T + 1); patch_t = np.zeros(T + 1); score_t = np.zeros(T + 1)
        for t in range(T + 1):
            if t > 0:
                nca.step(rng)
            if t == T_HIT and kind != "none":
                cells, val = (eye, face_s) if kind == "eye" else (patch, organ_s)
                nca.c[:, cells] = val; nca.mem[:, cells] = val; nca.r[:, cells] = 0
            g = m.cell_types(nca.c)
            eye_t[t] = (g[:, eye] == 2).mean()
            patch_t[t] = (g[:, patch] == 1).mean()
            score_t[t] = m.pattern_score(g).mean()
        organs_end = np.mean([(g[:, m.ORGANS[k]] == m.TARGET[m.ORGANS[k]]).mean(1) >= 0.5 for k in m.ORGANS])
        return eye_t, patch_t, score_t, organs_end

    res = {}
    for xi_m in XI_M:
        e0, p0, s0, o0 = run(xi_m, "none")
        e1, _, _, _ = run(xi_m, "eye")
        _, p2, _, _ = run(xi_m, "ectopic")
        k = f"{xi_m}"
        res.update({f"score_{k}": s0, f"organs_{k}": o0, f"eye_{k}": e1, f"patch_{k}": p2,
                    f"eye_undamaged_{k}": e0, f"patch_undamaged_{k}": p0})
    np.savez(out, **res)
    print("done", path)


def cache(lab):
    return "tradeoff_" + lab.replace(" ", "_").replace("=", "").replace("ε", "eps").replace("ξ", "xi") + ".npz"


def main():
    labs = {lab: f for lab, f in GENOMES.items() if os.path.exists(f)}
    procs = [subprocess.Popen([sys.executable, __file__, "eval", f, cache(lab)])
             for lab, f in labs.items() if not os.path.exists(cache(lab))]
    for p in procs:
        p.wait()
    R = {lab: dict(np.load(cache(lab))) for lab in labs}

    end = lambda x: x[-12:].mean()     # average over one period of the adult cycle
    print("\n%-28s %6s %9s %9s %9s %9s" % ("genome", "ξm", "organs", "score", "eye regr", "ectopic"))
    rows = {}
    for lab, r in R.items():
        rows[lab] = []
        for x in XI_M:
            k = f"{x}"
            row = (x, r[f"organs_{k}"], end(r[f"score_{k}"]), end(r[f"eye_{k}"]), end(r[f"patch_{k}"]))
            rows[lab].append(row)
            print("%-28s %6.2f %9.2f %9.1f %9.2f %9.2f" % ((lab,) + row))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    INK2, GRID = "#6b6b6b", "#e6e6e6"
    group = lambda lab: lab.rsplit(" s", 1)[0]
    groups = list(dict.fromkeys(group(l) for l in R))
    palette = ["#84b9f3", "#257de0", "#0e3d7e", "#f2a600", "#00b894", "#008a17", "#ec4647"]
    COL = {g: palette[i % len(palette)] for i, g in enumerate(groups)}
    MK = {"30": "o", "31": "s", "40": "o", "41": "s"}
    xs = np.arange(len(XI_M))

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.6))
    stab_of = lambda r: max(r[2], 0) / 256          # whole-pattern score at t=1500, clipped at 0
    ax = axs[0, 0]
    for lab, rr in rows.items():
        ax.plot(xs, [stab_of(r) for r in rr], color=COL[group(lab)], marker=MK[lab[-2:]], ms=5, lw=1.5)
    ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in XI_M])
    ax.set_xlabel("memory noise ξm (applied at test time)"); ax.set_ylabel("score / 256 (clipped at 0)")
    ax.set_title("Stability: whole-pattern score at t=1500 (no damage)", loc="left", fontsize=10)
    ax.set_ylim(-0.03, 1.03); ax.grid(axis="y", color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    panels = [
              (axs[0, 1], 3, "Correctability: erased eye (state + memory) regrown by t=1500", "fraction of eye cells correct"),
              (axs[1, 0], 4, "Correctability: ectopic organ patch (state+memory) cleared by t=1500", "fraction of patch cells correct")]
    for ax, j, title, ylab in panels:
        for lab, rr in rows.items():
            ax.plot(xs, [r[j] for r in rr], color=COL[group(lab)], marker=MK[lab[-2:]], ms=5, lw=1.5)
        ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in XI_M])
        ax.set_xlabel("memory noise ξm (applied at test time)"); ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontsize=10); ax.set_ylim(-0.03, 1.03)
        ax.axvspan(3.5, 5.5, color=GRID, alpha=0.5, lw=0)
        ax.text(5.45, 0.97, "most genomes\nalready broken here", ha="right", va="top", fontsize=8, color=INK2)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    ax = axs[1, 1]
    for lab, rr in rows.items():
        stab = [stab_of(r) for r in rr]
        corr = [(r[3] + r[4]) / 2 for r in rr]
        ax.plot(stab, corr, color=COL[group(lab)], lw=1.2, alpha=0.7)
        for (x, *_), st, co in zip(rr, stab, corr):
            ax.plot(st, co, marker=MK[lab[-2:]], color=COL[group(lab)], ms=4 + 2 * XI_M.index(x), mfc="none" if x == 0 else COL[group(lab)])
    ax.set_xlabel("stability (score / 256 at t=1500, no damage)"); ax.set_ylabel("correctability (mean of eye regrowth, patch cleared)")
    ax.set_title("Trade-off: one line per genome; bigger marker = more ξm", loc="left", fontsize=10)
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03); ax.grid(color=GRID, lw=0.8)
    ax.text(0.98, 0.98, "ideal\n(stable and self-correcting)", ha="right", va="top", fontsize=8, color=INK2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    handles = [Line2D([], [], color=COL[g], lw=2, label=g) for g in groups]
    handles += [Line2D([], [], color=INK2, marker="o", ls="", label="seed 30/40"),
                Line2D([], [], color=INK2, marker="s", ls="", label="seed 31/41")]
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("Stability vs correctability when the cells' memory itself is noisy (50 runs per point)", fontsize=11)
    fig.savefig("tradeoff.png", dpi=150)
    print("wrote tradeoff.png")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        evaluate(sys.argv[2], sys.argv[3])
    else:
        main()
