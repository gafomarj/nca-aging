"""
Test 6: a slow, self-written memory instead of a stored answer.

Each cell reads a noise-free running average of its OWN state, mem <- mem + eps*(c - mem),
initialised to its starting state.  It is not frozen: it follows the tissue, slowly.

  Arm A  same evolved egg every run (as Test 5 / controls), eps = 0.005, 0.02, 0.1, seeds 30-31
  Arm B  fresh corrupted face every run (p = 0.1), memory eps = 0.02 vs no memory, seeds 40-41

  python3 test6.py      # evaluates every genome (cached), prints a table, writes test6.png
"""
import os
import sys
import subprocess
import numpy as np
import test5 as t5

ARM_A = {
    **{f"control s{s}": f"genome_pre_s{s}.npz" for s in (30, 31, 32, 33)},
    **{f"prepattern-ref s{s}": f"genome_refprepattern_s{s}.npz" for s in (30, 31, 32, 33)},
    **{f"memory eps={e} s{s}": f"genome_mem{e}_s{s}.npz" for e in ("0.005", "0.02", "0.1") for s in (30, 31)},
}
ARM_B = {
    **{f"corrupt p0.1 no-memory s{s}": f"genome_p0.1_s{s}.npz" for s in (40, 41)},
    **{f"corrupt p0.1 memory eps=0.02 s{s}": f"genome_mem0.02_p0.1_s{s}.npz" for s in (40, 41)},
}
ALL = {**ARM_A, **ARM_B}
T = t5.T


def cache(lab):
    return f"test5_{lab.replace(' ', '_').replace('=', '')}.npz"


def evaluate_all():
    global ARM_A, ARM_B, ALL
    ARM_A = {k: v for k, v in ARM_A.items() if os.path.exists(v)}     # skip untrained genomes
    ARM_B = {k: v for k, v in ARM_B.items() if os.path.exists(v)}
    ALL = {**ARM_A, **ARM_B}
    procs = []
    for lab, f in ALL.items():
        if not os.path.exists(cache(lab)):
            procs.append(subprocess.Popen([sys.executable, "test5.py", "eval", f, cache(lab)]))
    for p in procs:
        p.wait()
    return {lab: dict(np.load(cache(lab))) for lab in ALL}


def regen(r, key):
    sm = t5.smooth25_rows(r[key])
    pre = sm[:, t5.T_ERASE - 15] >= 0.5
    return (sm[:, t5.T_CHECK] >= 0.5)[pre].mean() if pre.any() else np.nan


def main():
    R = evaluate_all()
    print("%-34s %7s %7s %8s %8s %9s %7s %7s %8s" % ("genome", "dev t35", "score", "life.125", "life.2",
          "life off", "regen0", "regen.125", "final.125"))
    fmt = lambda v: ">1465" if v is None else str(v)
    for lab, r in R.items():
        print("%-34s %7.1f %7s %8s %8s %9s %7.2f %7.2f %8.1f" % (
            lab, r["score_xi125"][:, 35].mean(), "", fmt(t5.median_life(r["organ_xi125"])),
            fmt(t5.median_life(r["organ_xi200"])),
            fmt(t5.median_life(r["organ_refoff"])) if "organ_refoff" in r else "-",
            regen(r, "regen_xi000"), regen(r, "regen_xi125"), r["score_xi125"][:, -1].mean()))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    INK2, GRID = "#6b6b6b", "#e6e6e6"
    tt = np.arange(T + 1)
    # one-hue ramp for the ordered eps values, neutral for control, a separate hue for the stored answer
    COLA = {"control": "#9c9c9c", "prepattern-ref": "#f2a600",
            "memory eps=0.1": "#84b9f3", "memory eps=0.02": "#257de0", "memory eps=0.005": "#0e3d7e"}
    COLB = {"corrupt p0.1 no-memory": "#9c9c9c", "corrupt p0.1 memory eps=0.02": "#257de0"}
    group = lambda lab: lab.rsplit(" s", 1)[0]

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.4))

    def style(ax, title, ylab):
        ax.set_title(title, loc="left", fontsize=10); ax.set_ylabel(ylab); ax.set_xlabel("NCA time step")
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.axvline(35, color=INK2, lw=1, ls=":")

    solvedA = {lab: R[lab]["score_xi125"][:, 35].mean() >= 250 for lab in ARM_A}
    for ax, key, xi in ((axs[0, 0], "organ_xi125", 0.125), (axs[0, 1], "organ_xi200", 0.2)):
        for lab in ARM_A:
            if solvedA[lab]:
                ax.plot(tt, t5.survival(R[lab][key]), color=COLA[group(lab)], lw=1.8)
        ax.set_ylim(0, 1.03)
        ax.text(1500, 0.975, "all memory genomes (and the stored answer) overlap here: 100% for 1500 steps",
                ha="right", va="top", fontsize=8, color=INK2)
        style(ax, f"Arm A (same egg) · organs present, ξ = {xi} after development",
              "fraction of organs present (50 runs × 3)")
    ax = axs[1, 0]
    for lab in ARM_A:
        if solvedA[lab] and group(lab).startswith("memory"):
            ax.plot(tt, t5.period_mean(R[lab]["cls_margin"][:, 2]), color=COLA[group(lab)], lw=1.8)
        elif solvedA[lab] and group(lab) == "control":
            ax.plot(tt, t5.period_mean(R[lab]["cls_margin"][:, 2]), color=COLA["control"], lw=1.8)
    ax.axhline(0, color=INK2, lw=1)
    ax.text(1500, 5.75, "memory genomes: pinned at the ±3 clip (margin 6)", ha="right", va="top",
            fontsize=8, color=INK2)
    style(ax, "Arm A · organ-cell margin (12-step avg.), ξ = 0.125", "target logit − best other (<0 = wrong)")
    ax = axs[1, 1]
    for lab in ARM_B:
        ax.plot(tt, t5.period_mean(R[lab]["score_xi125"].mean(0)), color=COLB[group(lab)], lw=1.8)
    style(ax, "Arm B (fresh corrupted face, p = 0.1) · mean score, ξ = 0.125",
          "2·(correct cells) − 256  (max 256)")
    handles = [Line2D([], [], color=c, lw=2, label=g + (" (stored answer, Test 5)" if g == "prepattern-ref" else ""))
               for g, c in COLA.items()]
    handles += [Line2D([], [], color=c, lw=2, ls="-", label="Arm B: " + g.replace("corrupt p0.1 ", ""))
                for g, c in COLB.items()]
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("Test 6 · slow self-written memory (mem ← mem + ε·(state − mem)); "
                 "only genomes that solved development shown in Arm A", fontsize=10.5)
    fig.savefig("test6.png", dpi=150)
    print("wrote test6.png")


if __name__ == "__main__":
    main()
