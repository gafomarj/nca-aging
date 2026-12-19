"""Snapshot figures (in the style of Figure 1) for the paper's interventions.

  python3 paper_snaps.py      -> paper/fig_snap_variants.png, fig_snap_noise.png, fig_snap_damage.png,
                                 fig_snap_graded.png   (simulations cached in paper_cache/snap_*.npz)

Each row shows one typical life (the life with the median final score of 50) of one typical genome
(the genome with the median retention among those that solve development), drawn at fixed times.
"""
import os
import subprocess
import sys

import numpy as np

CACHE = "paper_cache"
T = 1500
TIMES = [0, 35, 250, 500, 1000, 1500]
DMG_TIMES = [199, 200, 202, 210, 400, 1500]
N_RUNS = 50
EYE = (slice(4, 6), slice(4, 6))          # left eye
PATCH = (slice(7, 9), slice(6, 8))        # 2x2 face patch on the cheek


# ----------------------------------------------------------------------------- simulation (own process)
def simulate(path, out, xi_post, damage):
    d = np.load(path)
    os.environ["NCA_REF"] = str(d["ref"]) if "ref" in d.files else "none"
    for k, env in (("mem_eps", "NCA_MEM_EPS"), ("mem_xi", "NCA_MEM_XI")):
        if k in d.files:
            os.environ[env] = str(float(d[k]))
    for k, env in (("quiet", "NCA_QUIET"), ("soft", "NCA_SOFT")):
        os.environ[env] = "1" if (k in d.files and bool(d[k])) else "0"
    import nca_aging as m
    rng = np.random.default_rng(123)
    nca = m.NCA(d["G"][None]); nca.reset(batch=N_RUNS)
    face_s = m.PREPATTERN[m.TARGET == 1][0]; organ_s = m.PREPATTERN[m.TARGET == 2][0]
    times = DMG_TIMES if damage != "none" else TIMES
    snaps, score = {}, np.zeros((N_RUNS, T + 1))
    for t in range(T + 1):
        if t > 0:
            nca.step(rng, xi=m.XI if t <= 35 else xi_post)
        if t == 200 and damage != "none":
            cells, val = (EYE, face_s) if damage.startswith("eye") else (PATCH, organ_s)
            nca.c[:, cells[0], cells[1]] = val
            nca.r[:, cells[0], cells[1]] = 0.0
            if damage.endswith("both") and m.REF == "memory":
                nca.mem[:, cells[0], cells[1]] = val
        g = m.cell_types(nca.c)
        score[:, t] = m.pattern_score(g)
        if t in times:
            snaps[t] = g.copy()
    np.savez(out, score=score, times=np.array(times), **{f"g{t}": snaps[t] for t in times})


def job(path, xi_post=0.125, damage="none"):
    out = f"{CACHE}/snap_{os.path.basename(path)[:-4]}_xi{xi_post}_{damage}.npz"
    return path, out, xi_post, damage


def run_jobs(jobs, nproc=12):
    todo = [j for j in jobs if not os.path.exists(j[1])]
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    for i in range(0, len(todo), nproc):
        ps = [subprocess.Popen([sys.executable, __file__, "sim", p, o, str(x), dmg], env=env,
                               stdout=subprocess.DEVNULL) for p, o, x, dmg in todo[i:i + nproc]]
        for p in ps:
            p.wait()


# ----------------------------------------------------------------------------- choosing representatives
def typical_genome(tag, seeds):
    """genome with the median retention among those that solve development (paper_stats cache)"""
    import paper_stats as ps
    rows = []
    for s in seeds:
        f = f"{CACHE}/genome{tag}_s{s}.npz"
        if os.path.exists(f):
            r = ps.per_genome(f)
            if r["dev"] >= ps.SOLVED:
                rows.append((r["retention"], s))
    rows.sort()
    return f"genome{tag}_s{rows[len(rows) // 2][1]}.npz" if rows else None


def typical_life(score):
    end = score[:, -100:].mean(1)
    return int(np.argsort(end)[len(end) // 2])


# ----------------------------------------------------------------------------- drawing
def draw(rows, out, title, times_key="times", box=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle
    TISSUE = ListedColormap(["#3b2a6b", "#f2d16b", "#d43d3d"])
    INK, INK2 = "#222222", "#6b6b6b"
    ncol = len(np.load(rows[0][1])["times"])
    fig = plt.figure(figsize=(1.45 * ncol + 4.6, 1.55 * len(rows) + 0.9))
    gs = fig.add_gridspec(len(rows), ncol + 2, width_ratios=[1] * ncol + [0.35, 2.6], wspace=0.08, hspace=0.25)
    for i, (label, f, life, boxes) in enumerate(rows):
        d = np.load(f)
        times = d["times"]
        if boxes:   # damage rows: a typical life among those where the damaged region was intact before
            (y0, y1), (x0, x1) = (boxes[0].start, boxes[0].stop), (boxes[1].start, boxes[1].stop)
            g199 = d["g199"][:, y0:y1, x0:x1]
            want = 2 if (y1 - y0, x1 - x0) == (2, 2) and (y0, x0) == (4, 4) else 1
            ok = np.flatnonzero((g199 == want).all(axis=(1, 2)))
            end = d["score"][ok, -100:].mean(1)
            k = int(ok[np.argsort(end)[len(ok) // 2]])
        else:
            k = typical_life(d["score"]) if life is None else life
        for j, t in enumerate(times):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(d[f"g{t}"][k], cmap=TISSUE, vmin=0, vmax=2, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#cccccc")
            if boxes and t == 200:
                (y0, y1), (x0, x1) = (boxes[0].start, boxes[0].stop), (boxes[1].start, boxes[1].stop)
                ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.6))
            if i == 0:
                ax.set_title(f"t = {t}", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(label, fontsize=8.5, color=INK, rotation=0, ha="right", va="center", labelpad=8)
        ax = fig.add_subplot(gs[i, ncol + 1])
        sc = d["score"] / 256
        sm = lambda x: np.convolve(x, np.ones(25), "same") / np.convolve(np.ones_like(x), np.ones(25), "same")
        ax.plot(np.arange(sc.shape[1]), sm(sc.mean(0)), color="#257de0", lw=1.6, label="mean of 50 lives")
        ax.plot(np.arange(sc.shape[1]), sm(sc[k]), color=INK2, lw=1.0, label="life shown")
        ax.set_ylim(-0.3, 1.05); ax.set_xlim(0, sc.shape[1] - 1)
        ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=7, colors=INK2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if i == 0:
            ax.set_title("score / 256 (25-step average)", fontsize=9, color=INK)
            ax.legend(frameon=False, fontsize=7, loc="lower left")
        if i < len(rows) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("time step", fontsize=8, color=INK)
    pass  # titles go in the LaTeX captions
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("wrote", out)


def main():
    os.makedirs(CACHE, exist_ok=True); os.makedirs("paper", exist_ok=True)
    seeds = range(30, 40)
    variants = [("control", "_pre"), ("quiet number", "_quiet"), ("noisy memory", "_mem0.02_mxi0.125"),
                ("memory", "_mem0.02"), ("egg copy", "_refprepattern"), ("memory,\nsoft limit", "_soft_mem0.02")]
    vg = [(lab, typical_genome(tag, seeds)) for lab, tag in variants[1:]]
    # controls decline in two ways (organs fade in 4 of 6, organ cells scatter in 2 of 6): show one of each
    vg = [("control:\norgans fade", "genome_pre_s32.npz"), ("control:\norgans scatter", "genome_pre_s33.npz")] + vg
    graded = [(f"memory noise {x:g}", typical_genome(tag, range(30, 35)))
              for x, tag in [(0, "_mem0.02"), (0.25, "_mem0.02_mxi0.25"), (0.5, "_mem0.02_mxi0.5"),
                             (1.0, "_mem0.02_mxi1.0")]]
    ctrl = "genome_pre_s32.npz"
    memg = typical_genome("_mem0.02", seeds)
    noise_rows = [(f"noise {x:g}\nafter step 35", job(ctrl, x)) for x in (0.0, 0.06, 0.125, 0.2)]
    dmg_rows = [("control:\neye erased", job(ctrl, 0.125, "eye_state")),
                ("memory: eye\nstate erased", job(memg, 0.125, "eye_state")),
                ("memory: eye state\n+ memory erased", job(memg, 0.125, "eye_both")),
                ("memory: extra organ\n(state + memory)", job(memg, 0.125, "patch_both"))]
    jobs = [job(g) for _, g in vg + graded if g] + [j for _, j in noise_rows + dmg_rows]
    run_jobs(jobs)
    print("typical genomes:", vg, graded, "damage genome:", memg)
    draw([(lab, job(g)[1], None, None) for lab, g in vg if g], "paper/fig_snap_variants.png",
         "A typical life of a typical organism for each variant (noise 0.125 throughout)")
    draw([(lab, j[1], None, None) for lab, j in noise_rows], "paper/fig_snap_noise.png",
         f"One control organism ({ctrl[:-4].replace('genome_pre_', 'seed ')}) with different noise after development")
    draw([(lab, j[1], 0, EYE if "eye" in j[3] else PATCH) for lab, j in dmg_rows], "paper/fig_snap_damage.png",
         "Damage at t = 200 (white box), then normal noisy life")
    draw([(lab, job(g)[1], None, None) for lab, g in graded if g], "paper/fig_snap_graded.png",
         "Memory organisms evolved and living with increasingly noisy memories")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sim":
        simulate(sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5])
    else:
        main()
