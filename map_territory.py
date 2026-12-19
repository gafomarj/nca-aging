"""Where is the goal stored?  Push an adult's cells, switch noise off, see where they settle.

Panel A  one eye cell (and the whole left eye) pushed to a chosen organ margin; noise off for T_RELAX steps;
         where does the margin settle?  y = x means every value is a resting state.
Panel B  every cell pushed in a random direction by a chosen distance; noise off; how much of the push
         remains?  Tests whether large deviations are corrected while small ones are kept.
Panel C  noisy lifetimes; at each age the tissue is copied and relaxed without noise. The state it settles
         to is the pattern the rule would now hold, i.e. the organism's current "target".  Does it move?

  python3 map_territory.py eval <genome.npz> <out.npz>
  python3 map_territory.py                 # evaluate the three genomes and draw map_territory.png
"""
import os
import subprocess
import sys

import numpy as np

T_RELAX, AVG = 200, 12           # noise-free steps; average over the last 12 (adult cycle is 12 steps)
GENOMES = {
    "control (head start)": "genome_pre_s32.npz",
    "memory": "genome_mem0.02_s32.npz",
    "built from blank egg (fading signal)": "genome_fade_L30_s30.npz",
}
CACHE = "paper_cache"


def set_env(d):
    if "grid" in d.files:
        os.environ["NCA_GRID"] = str(int(d["grid"]))
    os.environ["NCA_REF"] = str(d["ref"]) if "ref" in d.files else "none"
    for k, env in (("mem_eps", "NCA_MEM_EPS"), ("mem_xi", "NCA_MEM_XI")):
        if k in d.files:
            os.environ[env] = str(float(d[k]))
    for k, env in (("t_dev", "NCA_TDEV"), ("fade0", "NCA_FADE0"), ("fade1", "NCA_FADE1")):
        if k in d.files:
            os.environ[env] = str(int(d[k]))
    for k, env in (("quiet", "NCA_QUIET"), ("soft", "NCA_SOFT"), ("blank", "NCA_BLANK")):
        os.environ[env] = "1" if (k in d.files and bool(d[k])) else "0"
    os.environ["NCA_TIES"] = str(d["ties"]) if "ties" in d.files else "first"
    os.environ["NCA_DIR"] = "1" if ("dir" in d.files and bool(d["dir"])) else "0"
    if "tsel" in d.files and int(d["tsel"][0]) != int(d["tsel"][1]):
        os.environ["NCA_TSEL"] = f"{int(d['tsel'][0])},{int(d['tsel'][1])}"
    os.environ["NCA_IOU"] = "1" if ("iou" in d.files and bool(d["iou"])) else "0"
    os.environ["NCA_TAVG"] = "1" if ("tavg" in d.files and bool(d["tavg"])) else "0"
    os.environ["NCA_NH"] = str(int(d["nh"]) - (1 if ("quiet" in d.files and bool(d["quiet"])) else 0)) if "nh" in d.files else "1"
    if "S" in d.files:
        os.environ["NCA_S"], os.environ["NCA_R"] = str(int(d["S"])), str(int(d["R"]))
    os.environ["NCA_BAL"] = "1" if ("balanced" in d.files and bool(d["balanced"])) else "0"


def evaluate(path, out):
    d = np.load(path)
    set_env(d)
    import nca_aging as m
    G = d["G"]
    margin = lambda c: c[..., 2] - np.maximum(c[..., 0], c[..., 1])

    def clone(src, idx):
        n = m.NCA(G[None])
        n.c = src.c[idx].copy(); n.r = src.r[idx].copy(); n.t = src.t
        if hasattr(src, "mem"):
            n.mem = src.mem[idx].copy()
        return n

    def relax(n, rng):
        acc = 0
        for i in range(T_RELAX):
            n.step(rng, xi=0.0)
            if i >= T_RELAX - AVG:
                acc = acc + n.c / AVG
        return acc                                   # cycle-averaged settled state

    rng = np.random.default_rng(5)
    # ---- one adult: develop with noise, then settle without noise --------------------------------
    adult = m.NCA(G[None]); adult.reset(batch=1)
    for t in range(100):
        adult.step(rng)
    for t in range(T_RELAX):
        adult.step(rng, xi=0.0)
    base = relax(clone(adult, [0]), rng)             # reference settled state (1, NY, NX, 4)
    res = {"adult_correct": (m.cell_types(base)[0] == m.TARGET).mean()}
    print("adult pattern correct:", res["adult_correct"])
    eye = m.ORGANS["left eye"] if "left eye" in m.ORGANS else m.ORGANS["organ"]
    ys, xs = np.nonzero(eye)
    cy, cx = ys[0], xs[0]                              # one eye cell
    nb = np.zeros_like(eye); nb[cy - 1:cy + 2, cx - 1:cx + 2] = True; nb[cy, cx] = False

    # ---- A: push the organ margin of one cell / the whole eye --------------------------------------
    m0 = np.linspace(-6, 6, 49)
    for name, mask in (("cell", (np.arange(m.NY)[:, None] == cy) & (np.arange(m.NX)[None] == cx)), ("eye", eye)):
        n = clone(adult, np.zeros(len(m0), int))
        c = n.c
        for k, v in enumerate(m0):        # organ = v/2, face = -v/2, background below both: margin = v
            c[k, mask, 2] = v / 2
            c[k, mask, 1] = -v / 2
            c[k, mask, 0] = np.minimum(c[k, mask, 0], -abs(v) / 2 - 0.01)
        tr = []
        n2 = clone(n, np.arange(len(m0)))
        for i in range(T_RELAX):
            tr.append((margin(n2.c)[:, mask].mean(-1), margin(n2.c)[:, nb].mean(-1)))
            n2.step(rng, xi=0.0)
        res[f"A_{name}_trace"] = np.array(tr)          # (T_RELAX, 2, len(m0))
        init = margin(c)[:, mask].mean(-1)
        fin_c = relax(n, rng)
        res[f"A_{name}_init"] = init
        res[f"A_{name}_final"] = margin(fin_c)[:, mask].mean(-1)
        res[f"A_{name}_types"] = (m.cell_types(fin_c) == m.TARGET).mean((1, 2))
        res[f"A_{name}_nb_shift"] = (margin(fin_c) - margin(base))[:, nb].mean(-1)
    res["A_base_margin"] = margin(base)[0, cy, cx]
    # every organ cell, one at a time, pushed down to margin 1 (still an organ cell)
    oy, ox = np.nonzero(m.TARGET == 2)
    n = clone(adult, np.zeros(len(oy), int))
    for k, (y, x) in enumerate(zip(oy, ox)):
        n.c[k, y, x, 2], n.c[k, y, x, 1] = 0.5, -0.5
        n.c[k, y, x, 0] = min(n.c[k, y, x, 0], -0.51)
    fin_c = relax(n, rng)
    own, nbs, nbflip = [], [], []
    for k, (y, x) in enumerate(zip(oy, ox)):
        msk = np.zeros((m.NY, m.NX), bool); msk[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2] = True; msk[y, x] = False
        own.append(margin(fin_c)[k, y, x])
        nbs.append((margin(fin_c)[k] - margin(base)[0])[msk].mean())
        nbflip.append((m.cell_types(fin_c)[k][msk] != m.cell_types(base)[0][msk]).sum())
    res["O_own"], res["O_nb_shift"], res["O_nb_flips"] = np.array(own), np.array(nbs), np.array(nbflip)
    res["O_base"] = margin(base)[0][oy, ox]
    # same whole-eye push to margin -6, but also wipe everything else the eye cells hold:
    # signal number, recurrent internal state, and slow memory (if any)
    n = clone(adult, [0])
    n.c[0, eye, 2], n.c[0, eye, 1], n.c[0, eye, 0] = -3.0, 3.0, -3.0
    n.c[0, eye, 3] = 0.0
    n.r[0, eye] = 0.0
    if hasattr(n, "mem"):
        n.mem[0, eye] = n.c[0, eye]
    wc = relax(n, rng)
    res["A_wipe_final"] = margin(wc)[0, eye].mean()
    res["A_wipe_eyecells"] = (m.cell_types(wc)[0][eye] == 2).sum()

    # ---- B: random push of every number in every cell, by RMS distance dist ------------------------
    dists = np.geomspace(0.03, 5.0, 14)
    K = 16
    n = clone(adult, np.zeros(len(dists) * K, int))
    z = rng.standard_normal(n.c.shape).astype(np.float32)
    lim = 10.0 if m.SOFT else m.C_LIM
    n.c = np.clip(n.c + np.repeat(dists, K)[:, None, None, None] * z, -lim, lim)
    d0 = np.sqrt(((n.c - adult.c[[0]]) ** 2).mean((1, 2, 3)))
    fin_c = relax(n, rng)
    d1 = np.sqrt(((fin_c - base) ** 2).mean((1, 2, 3)))
    res["B_d0_types"] = np.sqrt(((n0c := (np.clip(adult.c[[0]] + np.repeat(dists, K)[:, None, None, None] * z, -lim, lim)))[..., :3] - adult.c[[0]][..., :3]) ** 2).mean((1, 2, 3))
    res["B_d1_types"] = np.sqrt(((fin_c - base)[..., :3] ** 2).mean((1, 2, 3)))
    res["B_d0"], res["B_d1"] = d0, d1
    res["B_types"] = (m.cell_types(fin_c) == m.TARGET).mean((1, 2))
    res["B_dist"] = np.repeat(dists, K)

    # ---- C: the target over a noisy life ------------------------------------------------------------
    ages = np.array([60, 100, 200, 300, 500, 700, 1000, 1500])
    R = 20
    life = m.NCA(G[None]); life.reset(batch=R)
    tm, tt, sm = [], [], []
    for t in range(1, ages[-1] + 1):
        life.step(rng)
        if t in ages:
            tgt = relax(clone(life, np.arange(R)), rng)
            tm.append(margin(tgt)); tt.append(m.cell_types(tgt)); sm.append(margin(life.c))
    res["C_ages"] = ages
    res["C_target_margin"] = np.stack(tm)            # (ages, R, NY, NX)
    res["C_target_types"] = np.stack(tt)
    res["C_state_margin"] = np.stack(sm)
    res["base_margin"] = margin(base)[0]
    res["base_types"] = m.cell_types(base)[0]
    res["eye_cell"] = np.array([cy, cx])
    np.savez(out, **res)
    print("done", path)


ALL = ([f"genome_pre_s{s}.npz" for s in range(30, 40)] + [f"genome_mem0.02_s{s}.npz" for s in range(30, 40)]
       + [f"genome_fade_L30_s{s}.npz" for s in range(30, 35)])


def main(files):
    os.makedirs(CACHE, exist_ok=True)
    todo = [f for f in files if os.path.exists(f)]
    running = []
    for f in todo:
        while len(running) >= 12:
            running = [p for p in running if p.poll() is None]
            import time; time.sleep(0.5)
        running.append(subprocess.Popen([sys.executable, __file__, "eval", f, f"{CACHE}/mt_{f}"],
                                        stdout=subprocess.DEVNULL))
    for p in running:
        p.wait()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        evaluate(sys.argv[2], sys.argv[3])
    elif len(sys.argv) > 1 and sys.argv[1] == "all":
        main(ALL)
    else:
        main(list(GENOMES.values()))
