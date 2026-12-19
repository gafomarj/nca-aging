"""
Test 5: does a protected, noise-free reference stop aging?

  python3 test5.py eval <genome.npz> <out.npz>   # one genome (sets NCA_REF from the file)
  python3 test5.py all                           # evaluate all genomes below + plot test5.png

For each genome (50 runs each, 1500 steps):
  - development score at t = 35
  - organ survival with noise xi = 0.125 (paper) and 0.2 after development
  - ablation: reference input switched off after t = 35 (reference genomes only)
  - organ / face / background margins (target logit - best other)
  - regeneration: erase the left eye at t = 200 (cells set to a face-type state, memory reset),
    with noise off and with xi = 0.125; is it present again at t = 400?
"""
import os
import sys
import subprocess
import numpy as np

GENOMES = {   # label -> (file, group)
    **{f"control s{s}": (f"genome_pre_s{s}.npz", "control (no reference)") for s in (30, 31, 32, 33)},
    **{f"prepattern-ref s{s}": (f"genome_refprepattern_s{s}.npz", "stored prepattern reference") for s in (30, 31, 32, 33)},
    **{f"position-ref s{s}": (f"genome_refposition_s{s}.npz", "position reference") for s in (30, 31, 32, 33)},
}
N_RUNS, T, T_ERASE, T_CHECK = 50, 1500, 200, 400


def evaluate(path, out):
    d = np.load(path)
    os.environ["NCA_REF"] = str(d["ref"]) if "ref" in d.files else "none"
    if "mem_eps" in d.files:
        os.environ["NCA_MEM_EPS"] = str(float(d["mem_eps"]))
    if "mem_xi" in d.files:
        os.environ["NCA_MEM_XI"] = str(float(d["mem_xi"]))
    for k, env in (("t_dev", "NCA_TDEV"), ("fade0", "NCA_FADE0"), ("fade1", "NCA_FADE1")):
        if k in d.files:
            os.environ[env] = str(int(d[k]))
    for k, env in (("quiet", "NCA_QUIET"), ("soft", "NCA_SOFT")):
        os.environ[env] = "1" if (k in d.files and bool(d[k])) else "0"
    start_p = float(d["start_p"]) if "start_p" in d.files and np.isfinite(d["start_p"]) else None
    import nca_aging as m
    G = d["G"]
    mask_eye = m.ORGANS["left eye"]

    def run(xi_post, ref_off=False, erase=False, margins=False, seed=123):
        rng = np.random.default_rng(seed)
        nca = m.NCA(G[None]); nca.reset(batch=N_RUNS)
        if start_p is not None:                       # trained from corrupted starts
            nca.set_state(m.corrupted_start(N_RUNS, start_p, rng))
        organ = np.zeros((N_RUNS, T + 1, 3)); score = np.zeros((N_RUNS, T + 1))
        cls = np.zeros((T + 1, 3)) if margins else None
        for t in range(T + 1):
            if t > 0:
                if t == m.T_DEV + 1 and ref_off:
                    nca.ref_on = False
                nca.step(rng, xi=m.XI if t <= m.T_DEV else xi_post)
            if erase and t == T_ERASE:
                nca.c[:, mask_eye] = m.PREPATTERN[m.TARGET == 1][0]      # a face-type state
                nca.r[:, mask_eye] = 0.0                                  # wipe cell memory
            g = m.cell_types(nca.c)
            score[:, t] = m.pattern_score(g)
            for j, k in enumerate(m.ORGANS):
                organ[:, t, j] = (g[:, m.ORGANS[k]] == m.TARGET[m.ORGANS[k]]).mean(1)
            if margins:
                L = nca.c[..., :m.NG]
                tl = np.take_along_axis(L, np.broadcast_to(m.TARGET[None, ..., None], L.shape[:3] + (1,)), -1)[..., 0]
                mg = tl - np.where(np.eye(m.NG)[m.TARGET][None] > 0, -np.inf, L).max(-1)
                for k in range(m.NG):
                    cls[t, k] = mg[:, m.TARGET == k].mean()
        return organ, score, cls

    res = {}
    o, sc, cls = run(m.XI, margins=True)
    res.update(organ_xi125=o, score_xi125=sc, cls_margin=cls)
    res["organ_xi200"], res["score_xi200"], _ = run(0.2)
    res["organ_xi000"], res["score_xi000"], _ = run(0.0)
    if m.NREF:
        res["organ_refoff"], res["score_refoff"], _ = run(m.XI, ref_off=True)
    for name, xi in (("regen_xi000", 0.0), ("regen_xi125", m.XI)):
        o, _, _ = run(xi, erase=True, seed=7)
        res[name] = o[:, :, 0]                       # left-eye score over time
    res["ref"] = m.REF
    res["start_p"] = np.nan if start_p is None else start_p
    np.savez(out, **res)
    print(f"{path}: ref={m.REF}  dev score t=35 {res['score_xi125'][:, m.T_DEV].mean():.1f}")


def smooth25(x):
    k = np.ones(25)
    return np.convolve(x, k, mode="same") / np.convolve(np.ones_like(x), k, mode="same")


def survival(organ):
    return (np.apply_along_axis(smooth25, 1, organ) >= 0.5).mean(axis=(0, 2))


def median_life(organ, t_dev=35):
    s = survival(organ)
    below = np.flatnonzero(s[t_dev:] < 0.5 * s[t_dev])
    return None if len(below) == 0 else int(below[0])


def plot_all():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = {lab: dict(np.load(f"test5_{lab.replace(' ', '_')}.npz")) for lab in GENOMES}
    groups = ["control (no reference)", "stored prepattern reference", "position reference"]
    COL = {groups[0]: "#6b6b6b", groups[1]: "#257de0", groups[2]: "#008a17"}
    INK2, GRID = "#6b6b6b", "#e6e6e6"

    print("\n%-20s %8s %8s %8s %8s %10s %10s %10s" % ("genome", "dev t35", "organs35", "life.125",
          "life.2", "life refoff", "regen xi0", "regen.125"))
    solved = {}
    for lab, r in R.items():
        dev = r["score_xi125"][:, 35].mean()
        org35 = r["organ_xi125"][:, 35].mean()
        solved[lab] = dev >= 250
        lr = median_life(r["organ_refoff"]) if "organ_refoff" in r else "-"
        reg = []
        for k in ("regen_xi000", "regen_xi125"):
            pre_ok = smooth25_rows(r[k])[:, T_ERASE - 15] >= 0.5      # eye present just before erasure
            post_ok = smooth25_rows(r[k])[:, T_CHECK] >= 0.5
            reg.append(f"{post_ok[pre_ok].mean():.2f} ({pre_ok.sum()})" if pre_ok.any() else "n/a")
        fmt = lambda v: ">1465" if v is None else str(v)
        print("%-20s %8.1f %8.2f %8s %8s %10s %10s %10s" % (
            lab, dev, org35, fmt(median_life(r["organ_xi125"])), fmt(median_life(r["organ_xi200"])),
            fmt(lr) if lr != "-" else "-", reg[0], reg[1]))

    nsolved = {g: [lab.split()[-1] for lab in R if solved[lab] and GENOMES[lab][1] == g] for g in groups}
    glabel = {g: f"{g} ({len(v)}: {', '.join(v)})" for g, v in nsolved.items()}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    tt = np.arange(T + 1)

    def style(ax, title, ylab):
        ax.set_title(title, loc="left", fontsize=10); ax.set_ylabel(ylab); ax.set_xlabel("NCA time step")
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.axvline(35, color=INK2, lw=1, ls=":")

    for ax, key, xi in ((axs[0, 0], "organ_xi125", 0.125), (axs[0, 1], "organ_xi200", 0.2)):
        seen = set()
        for lab, r in R.items():
            if not solved[lab]:
                continue
            g = GENOMES[lab][1]
            ax.plot(tt, survival(r[key]), color=COL[g], lw=1.8, label=glabel[g] if g not in seen else None)
            seen.add(g)
        ax.set_ylim(0, 1.03)
        style(ax, f"Organs present, noise ξ = {xi} after development\n(only genomes that solved development)",
              "fraction of organs present (50 runs × 3)")

    ax = axs[1, 0]
    seen = set()
    for lab, r in R.items():
        if "organ_refoff" not in r or not solved[lab]:
            continue
        g = GENOMES[lab][1]
        ax.plot(tt, survival(r["organ_xi125"]), color=COL[g], lw=1.8,
                label=f"{g}: reference on" if g not in seen else None)
        ax.plot(tt, survival(r["organ_refoff"]), color=COL[g], lw=1.8, ls="--",
                label=f"{g}: reference switched off at t=35" if g not in seen else None)
        seen.add(g)
    ax.set_ylim(0, 1.03)
    style(ax, "Ablation: reference on (solid) vs switched off at t=35 (dashed), ξ = 0.125", "fraction of organs present")

    ax = axs[1, 1]
    seen = set()
    for lab, r in R.items():
        if not solved[lab]:
            continue
        g = GENOMES[lab][1]
        ax.plot(tt, period_mean(r["cls_margin"][:, 2]), color=COL[g], lw=1.8, label=glabel[g] if g not in seen else None)
        seen.add(g)
    ax.axhline(0, color=INK2, lw=1)
    ax.text(1500, 5.75, "saturated: states pinned at the ±3 clip", ha="right", va="top", fontsize=8, color=INK2)
    style(ax, "Organ-cell margin (target − best other; 12-step avg.), ξ = 0.125", "margin (<0 = wrong type)")

    fig.suptitle("Test 5 · does a protected, noise-free reference stop aging?  (selection still only at t = 35)",
                 fontsize=11)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COL[g], lw=2, label=glabel[g]) for g in groups]
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig("test5.png", dpi=150)
    print("wrote test5.png")


def smooth25_rows(x):
    return np.apply_along_axis(smooth25, 1, x)


def period_mean(x, P=12):
    c = np.cumsum(x); y = x.astype(float).copy()
    y[P - 1:] = (c[P - 1:] - np.concatenate([[0], c[:-P]])) / P
    return y


if __name__ == "__main__":
    if sys.argv[1] == "eval":
        evaluate(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "all":
        procs = []
        for lab, (f, _) in GENOMES.items():
            out = f"test5_{lab.replace(' ', '_')}.npz"
            if not os.path.exists(out):
                procs.append(subprocess.Popen([sys.executable, __file__, "eval", f, out]))
        for p in procs:
            p.wait()
        plot_all()
    elif sys.argv[1] == "plot":
        plot_all()
