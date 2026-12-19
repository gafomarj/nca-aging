"""8x8 test bed, blank egg, NO fading signal, only weights evolved: with vs without a slow memory (starts at zero).

  python3 g8repro.py            # after training: push tests, long lives, memory switched off; table + g8repro.png
  python3 g8repro.py ablate <genome.npz> <out.npz>
"""
import os
import subprocess
import sys
import time

import numpy as np

ARMS = [("no memory", [f"genome_g8repro_s{s}.npz" for s in range(60, 70)], "#008a17"),
        ("memory (starts at zero)", [f"genome_g8repro_mem_s{s}.npz" for s in range(60, 70)], "#257de0")]
CACHE = "paper_cache"


def ablate(path, out):
    """50 lives at noise 0.125 for 1500 steps; memory input switched off after step 100 (or not)."""
    from map_territory import set_env
    d = np.load(path); set_env(d)
    import nca_aging as m
    G = d["G"]
    res = {}
    for off in (False, True):
        rng = np.random.default_rng(3)
        n = m.NCA(G[None]); n.reset(batch=50)
        organs, score = [], []
        for t in range(1, 1501):
            if off and t == 101:
                n.ref_on = False                    # fading signal is already zero; this removes the memory input
            n.step(rng)
            if t % 10 == 0:
                g = m.cell_types(n.c)
                organs.append(((g == 2) & (m.TARGET == 2)).sum((1, 2)) / (m.TARGET == 2).sum())
                score.append((g == m.TARGET).mean((1, 2)))
        res[f"organs_{'off' if off else 'on'}"] = np.array(organs)
        res[f"correct_{'off' if off else 'on'}"] = np.array(score)
    g = m.cell_types(n.c)
    np.savez(out, **res)


def ix6(fl):
    return int(np.argmin(np.abs(fl["xis"] - 0.6)))   # index of noise level 0.6


def run_all():
    jobs = []
    for _, fs, _ in ARMS:
        for f in fs:
            if not os.path.exists(f):
                continue
            jobs.append([sys.executable, "map_territory.py", "eval", f, f"{CACHE}/mt_{f}"])
            jobs.append([sys.executable, "flips.py", "eval", f, f"{CACHE}/flips_{f}", "20000", "0.125,0.4,0.6"])
            jobs.append([sys.executable, __file__, "ablate", f, f"{CACHE}/abl_{f}"])
    running = []
    for j in jobs:
        if os.path.exists(j[-1] if "flips" not in j[1] else j[4]):
            continue
        while len([p for p in running if p.poll() is None]) >= 12:
            time.sleep(1)
        running.append(subprocess.Popen(j, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    for p in running:
        p.wait()


def summarize():
    import nca_aging as m
    rows = {}
    print(f"{'genome':28s} {'solved':>6s} {'slope':>6s} {'pushleft':>8s} {'tgtchg':>7s} {'org20k@.125':>11s} "
          f"{'wrong@.6 2k/20k':>16s} {'org1500 mem off':>15s}")
    for arm, fs, _ in ARMS:
        rows[arm] = []
        for f in fs:
            if not os.path.exists(f"{CACHE}/mt_{f}"):
                continue
            mt = np.load(f"{CACHE}/mt_{f}"); fl = np.load(f"{CACHE}/flips_{f}"); ab = np.load(f"{CACHE}/abl_{f}")
            solved = (mt["base_types"][m.TARGET == 2] == 2).mean() >= 0.9 and mt["adult_correct"] >= 0.95
            x, y = mt["A_cell_init"], mt["A_cell_final"]; s = (x >= -2) & (x <= 4)
            slope = np.polyfit(x[s], y[s], 1)[0]
            D = mt["B_dist"]; r = mt["B_d1_types"] / np.maximum(mt["B_d0_types"], 1e-9)
            tm = mt["C_target_margin"]
            t = fl["times"]
            row = dict(f=f, solved=solved, slope=slope, pushleft=np.median(r[D < 0.3]),
                       tgt=np.abs(tm[-1] - tm[0]).mean(), org20k=fl["organs"][-1][0],
                       w2k=fl["wrong"][(t > 1000) & (t <= 3000)].mean(0)[ix6(fl)], w20k=fl["wrong"][t > 18000].mean(0)[ix6(fl)],
                       off=ab["organs_off"][-1].mean(), on=ab["organs_on"][-1].mean())
            rows[arm].append(row)
            print(f"{f:28s} {str(solved):>6s} {slope:6.2f} {row['pushleft']:8.2f} {row['tgt']:7.2f} {row['org20k']:11.2f} "
                  f"{row['w2k']:7.1f}/{row['w20k']:<7.1f} {row['off']:9.2f} (on {row['on']:.2f})")
    return rows


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8))
    plt.subplots_adjust(wspace=0.4)
    for j, (arm, fs, col) in enumerate(ARMS):
        for f in fs:
            if not os.path.exists(f"{CACHE}/mt_{f}"):
                continue
            mt = np.load(f"{CACHE}/mt_{f}"); fl = np.load(f"{CACHE}/flips_{f}"); ab = np.load(f"{CACHE}/abl_{f}")
            ok = [r for r in rows[arm] if r["f"] == f][0]["solved"]
            ls = "-" if ok else ":"
            axs[0].plot(mt["A_cell_init"], mt["A_cell_final"] + (j - 0.5) * 0.15, color=col, lw=1.2, ls=ls, alpha=0.8)
            axs[1].plot(fl["times"], fl["organs"][:, 0], color=col, lw=1.1, ls=ls, alpha=0.8)
            axs[2].plot(fl["times"], fl["organs"][:, ix6(fl)], color=col, lw=1.1, ls=ls, alpha=0.8)
            tt = np.arange(10, 1501, 10)
            if "_mem" in f:          # only organisms that have a memory to switch off
                axs[3].plot(tt, ab["organs_off"].mean(1), color=col, lw=1.1, ls=ls, alpha=0.8)
    axs[0].plot([-6, 6], [-6, 6], ls="--", color=INK2, lw=1)
    axs[0].set_xlabel("organ margin right after the push"); axs[0].set_ylabel("organ margin after\n200 noise-free steps")
    axs[0].set_title("Push one organ cell", loc="left")
    for ax, ttl in ((axs[1], "Organ cells present, noise 0.125"), (axs[2], "Organ cells present, noise 0.6")):
        ax.set_xlabel("age (steps)"); ax.set_ylim(-0.04, 1.06); ax.set_title(ttl, loc="left")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:g}k" if v else "0"))
    axs[1].set_ylabel("fraction of organ cells present")
    axs[3].axvline(100, color=INK2, lw=0.8, ls="--")
    axs[3].text(110, 0.05, "memory input\nswitched off", fontsize=8, color=INK2)
    axs[3].set_xlabel("age (steps)"); axs[3].set_ylim(-0.04, 1.06)
    axs[3].set_title("Memory organisms: memory input\nswitched off at step 100", loc="left")
    for ax in axs:
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    hs = [plt.Line2D([], [], color=c, lw=2) for _, _, c in ARMS] + [plt.Line2D([], [], color=INK2, ls=":", lw=1.5)]
    fig.legend(hs, [a for a, _, _ in ARMS] + ["did not solve development"], frameon=False, ncol=3,
               loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.savefig("g8repro.png", dpi=160, bbox_inches="tight")
    print("wrote g8repro.png")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ablate":
        ablate(sys.argv[2], sys.argv[3])
    else:
        run_all()
        figure(summarize())
