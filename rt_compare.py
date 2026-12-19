"""Scoring-rule comparison on the 16x16 head-start face.
Groups: _pre (r_T=1, penalty on every unchanged step), _pre_rt25 (r_T=0.25, as written),
_pre_rt25sub (r_T=0.25, penalty only while the pattern is wrong).
Per genome: 30 lives, noise kept or switched off after step 35.
  python3 rt_compare.py            -> rt_table.txt, paper/fig_scoring.png
"""
import os, sys, subprocess, numpy as np
GROUPS = [("r_T=1, as written", "_pre"), ("r_T=0.25, as written", "_pre_rt25"), ("r_T=0.25, penalty only while wrong", "_pre_rt25sub")]
SEEDS = range(30, 36)
TIMES = [35, 36, 37, 40, 60, 100, 300, 1500]
CACHE = "paper_cache"


def evaluate(path, out):
    import nca_aging as m
    G = np.load(path)["G"]
    res = {}
    for name, xi_after in (("noise", m.XI), ("quiet", 0.0)):
        rng = np.random.default_rng(7)
        nca = m.NCA(G[None]); nca.reset(batch=30)
        sc = np.zeros((30, 1501)); org = np.zeros((30, 1501))
        om = m.TARGET == 2
        for t in range(1501):
            if t > 0:
                nca.step(rng, xi=m.XI if t <= 35 else xi_after)
            g = m.cell_types(nca.c)
            sc[:, t] = m.pattern_score(g); org[:, t] = (g[:, om] == 2).mean(1)
        res[f"score_{name}"] = sc; res[f"organ_{name}"] = org
    np.savez(out, **res)


def main():
    os.makedirs(CACHE, exist_ok=True)
    procs = []
    for _, tag in GROUPS:
        for s in SEEDS:
            g, o = f"genome{tag}_s{s}.npz", f"{CACHE}/rt{tag}_s{s}.npz"
            if os.path.exists(g) and not os.path.exists(o):
                procs.append(subprocess.Popen([sys.executable, __file__, "eval", g, o], env=dict(os.environ, VECLIB_MAXIMUM_THREADS="1")))
    for p in procs: p.wait()
    lines = ["group / seed            score at step " + " ".join(f"{t:>6d}" for t in TIMES) + "   noise-free@1500  organs@1500"]
    summ = {}
    for lab, tag in GROUPS:
        rows = []
        for s in SEEDS:
            f = f"{CACHE}/rt{tag}_s{s}.npz"
            if not os.path.exists(f): continue
            d = np.load(f); sc = d["score_noise"].mean(0)
            rows.append((s, d))
            lines.append(f"{lab[:22]:22s} s{s}  " + " ".join(f"{sc[t]:6.0f}" for t in TIMES)
                         + f"   {d['score_quiet'][:, 1500].mean():8.0f}     {d['organ_noise'][:, 1500].mean():6.2f}")
        summ[lab] = rows
    open("rt_table.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharey="row", gridspec_kw=dict(height_ratios=[1, 1.2]))
    for j, (lab, rows) in enumerate(summ.items()):
        top, ax = axes[0, j], axes[1, j]
        for s, d in rows:
            solved = d["score_noise"][:, 35].mean() >= 250
            col = "#257de0" if solved else "#9aa4b1"
            top.plot(np.arange(30, 61), d["score_noise"].mean(0)[30:61] / 256, "-", color=col, lw=1.0, marker="o", ms=2)
            for key, ls in (("score_noise", "-"), ("score_quiet", ":")):
                y = d[key].mean(0) / 256
                y = np.convolve(np.pad(y, 12, mode="edge"), np.ones(25) / 25, "valid")
                ax.plot(np.arange(1501), y, ls, color=col, lw=1.2, alpha=0.9)
        top.axvline(35, color="#e34948", lw=0.8); top.set_xlim(30, 60); top.set_title(lab, fontsize=9)
        top.spines[["top", "right"]].set_visible(False); top.set_xlabel("step (every step, no averaging)", fontsize=8)
        ax.axvline(35, color="#6b7280", lw=0.8); ax.set_xscale("symlog", linthresh=50); ax.set_xlim(0, 1500)
        ax.set_xlabel("step"); ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("score / 256")
    axes[1, 0].set_ylabel("score / 256 (25-step mean)")
    axes[1, 0].plot([], [], "-", color="#257de0", label="solved development, noise kept")
    axes[1, 0].plot([], [], ":", color="#257de0", label="noise off after step 35")
    axes[1, 0].plot([], [], "-", color="#9aa4b1", label="did not solve development")
    axes[1, 0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig("paper/fig_scoring.png", dpi=200); print("wrote paper/fig_scoring.png")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        evaluate(sys.argv[2], sys.argv[3])
    else:
        main()
