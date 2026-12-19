"""Development difficulty on the 16x16 face from a blank egg: network size, population, scoring.
   python3 devsize.py eval <genome> <out>   |   python3 devsize.py   (all + figure devsize.png)"""
import os, sys, subprocess, numpy as np
ARMS = [("S=R=8", "_f16_n8"), ("S=R=8, pop 256", "_f16_n8_pop256"), ("S=R=16", "_f16_n16"),
        ("S=R=16, balanced score", "_f16_n16_bal"), ("S=R=32", "_f16_n32")]
SEEDS = range(80, 84)
TIMES = [0, 5, 10, 20, 35, 100, 300, 1500]

def evaluate(path, out):
    d = np.load(path)
    from map_territory import set_env
    set_env(d)
    os.environ["NCA_S"], os.environ["NCA_R"] = str(int(d["S"])), str(int(d["R"]))
    import nca_aging as m
    sc, org, snaps = m.lifetime(d["G"], n_runs=30, T=1500, snap_times=TIMES)
    np.savez(out, score=sc / m.N_CELLS, snaps=np.stack([snaps[t][0] for t in TIMES]),
             **{f"org_{k.replace(' ', '_')}": v for k, v in org.items()},
             correct35=(sc[:, 35] + m.N_CELLS) / (2 * m.N_CELLS))

def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    jobs = []
    for _, tag in ARMS:
        for s in SEEDS:
            g, o = f"genome{tag}_s{s}.npz", f"paper_cache/dev{tag}_s{s}.npz"
            if os.path.exists(g) and not os.path.exists(o):
                jobs.append(subprocess.Popen(["python3", __file__, "eval", g, o],
                            env={**os.environ, "VECLIB_MAXIMUM_THREADS": "1"}))
            if len(jobs) >= 12:
                [j.wait() for j in jobs]; jobs = []
    [j.wait() for j in jobs]
    organs = ["left_eye", "right_eye", "mouth"]
    fig = plt.figure(figsize=(12, 9)); gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.5], hspace=0.3)
    ax = fig.add_subplot(gs[0])
    best = {}
    for i, (lab, tag) in enumerate(ARMS):
        for s in SEEDS:
            f = f"paper_cache/dev{tag}_s{s}.npz"
            if not os.path.exists(f): continue
            d = np.load(f); o35 = np.mean([d[f"org_{k}"][:, 35].mean() for k in organs])
            o1500 = np.mean([d[f"org_{k}"][:, 1500].mean() for k in organs])
            ax.plot(i - 0.08, o35, "o", color="#1f77b4", ms=7); ax.plot(i + 0.08, o1500, "s", color="#d62728", ms=6, mfc="none")
            print(f"{lab:26s} s{s}: correct@35 {d['correct35'].mean():.3f}  organs@35 {o35:.2f}  organs@300 "
                  f"{np.mean([d[f'org_{k}'][:, 300].mean() for k in organs]):.2f}  organs@1500 {o1500:.2f}")
            if o35 >= best.get(lab, (-1,))[0]: best[lab] = (o35, d["snaps"], s)
    ax.set_xticks(range(len(ARMS))); ax.set_xticklabels([a for a, _ in ARMS]); ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("fraction of organ cells correct\n(eyes and mouth, mean of 30 lives)")
    ax.plot([], [], "o", color="#1f77b4", label="step 35 (scored)"); ax.plot([], [], "s", color="#d62728", mfc="none", label="step 1500")
    ax.legend(frameon=False, loc="upper left"); ax.grid(axis="y", color="#e6e6e6")
    ax.set_title("16×16 face from a blank egg, scored at a random step 30–40 (one dot per organism)", loc="left", fontsize=10)
    sub = gs[1].subgridspec(len(ARMS), len(TIMES), wspace=0.05, hspace=0.15)
    cm = ListedColormap(["#ffffff", "#3b2a6b", "#f2d16b", "#d43d3d"])
    for i, (lab, _) in enumerate(ARMS):
        if lab not in best: continue
        _, sn, s = best[lab]
        for j, t in enumerate(TIMES):
            a = fig.add_subplot(sub[i, j]); a.imshow(sn[j], cmap=cm, vmin=-1, vmax=2); a.set_xticks([]); a.set_yticks([])
            if i == 0: a.set_title(f"step {t}", fontsize=9)
            if j == 0: a.set_ylabel(f"{lab}\ns{s}", fontsize=8, rotation=0, ha="right", va="center")
    fig.savefig("devsize.png", dpi=140, bbox_inches="tight"); print("wrote devsize.png")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval": evaluate(sys.argv[2], sys.argv[3])
    else: main()
