"""8x8 test bed: lifetimes of organisms grown from random starting states (only network weights evolved).

For each genome (own process): 50 lives x 1500 steps, each from a fresh random state, noise 0.125
  - score per step (max 64), organ cells still organ per step, snapshots
  - the same 50 lives with noise switched off after step 35
  - nudge test at t0 in T0: organ number of organ cells lowered by 0.5 in a copy, both continue 100 steps
    without noise; persist = fraction of the nudge kept (1 = kept, 0 = corrected)
  python3 tb_analysis.py <tag> [<tag> ...]     e.g. _g8r _g8r_mem
"""
import os
import subprocess
import sys

import numpy as np

CACHE = "paper_cache"
T, N = 1500, 50
SNAPS = [0, 5, 10, 20, 35, 250, 500, 1000, 1500]
T0 = [5, 10, 20, 35, 100, 300, 1000]
DELTA, TAU = 0.5, 100
XIS = [0.15, 0.2, 0.25, 0.3, 0.4]          # noise after development, for the lifetime-vs-noise test
SEEDS = list(range(50, 56)) + list(range(60, 80))


def loss_times(organ):
    """per life: first step after 35 at which the organ (25-step average) is less than half present"""
    k = np.ones(25)
    sm = np.apply_along_axis(lambda x: np.convolve(x, k, "same") / np.convolve(np.ones_like(x), k, "same"), 1, organ)
    out = []
    for row in sm:
        idx = np.flatnonzero(row[36:] < 0.5)
        out.append(36 + idx[0] if len(idx) else np.inf)
    return np.array(out)


def evaluate(path, out):
    d = np.load(path)
    os.environ["NCA_GRID"] = "8"
    os.environ["NCA_T8"] = str(d["t8"]) if "t8" in d.files else "one"
    os.environ["NCA_REF"] = str(d["ref"]) if "ref" in d.files else "none"
    if "mem_eps" in d.files:
        os.environ["NCA_MEM_EPS"] = str(float(d["mem_eps"]))
    import nca_aging as m
    org = m.TARGET == 2
    global RANDOM_START
    # random-start organisms were trained with start_p = 1; evolved-egg organisms start from their egg
    RANDOM_START = "start_p" in d.files and np.isfinite(d["start_p"])
    res = {} if RANDOM_START else {"egg_correct": (m.cell_types(m.unpack(d["G"][None])["c0"])[0] == m.TARGET).mean()}
    margin = lambda c: (c[..., 2] - np.maximum(c[..., 0], c[..., 1]))[:, org].mean(-1)
    for xi_post in (0.125, 0.0):
        rng = np.random.default_rng(123)
        nca = m.NCA(d["G"][None]); nca.reset(batch=N)
        if RANDOM_START:
            nca.set_state(m.corrupted_start(N, 1.0, rng))       # fresh random start for every life
        score = np.zeros((N, T + 1)); organ = np.zeros((N, T + 1)); persist = []
        for t in range(T + 1):
            if t > 0:
                nca.step(rng, xi=m.XI if t <= 35 else xi_post)
            g = m.cell_types(nca.c)
            score[:, t] = m.pattern_score(g); organ[:, t] = (g[:, org] == 2).mean(1)
            if xi_post > 0 and t in SNAPS:
                res[f"g{t}"] = g.copy()
            if xi_post > 0 and t in T0:
                tw = m.NCA(d["G"][None]); tw.reset(batch=2 * N)
                tw.c = np.concatenate([nca.c, nca.c]).copy(); tw.r = np.concatenate([nca.r, nca.r]).copy()
                if m.REF == "memory":
                    tw.mem = np.concatenate([nca.mem, nca.mem]).copy()
                tw.c[N:, org, 2] -= DELTA
                acc = 0
                for i in range(TAU):
                    tw.step(rng, xi=0.0)
                    if i >= TAU - 12:
                        acc = acc + margin(tw.c) / 12
                persist.append(np.median((acc[:N] - acc[N:]) / DELTA))
        k = "noisy" if xi_post > 0 else "quiet"
        res[f"score_{k}"] = score; res[f"organ_{k}"] = organ
        if xi_post > 0:
            res["persist"] = np.array(persist)
            res["pinned"] = (nca.c[:, org, 2] >= 2.99).mean()
    for xi in XIS:
        rng = np.random.default_rng(7)
        nca = m.NCA(d["G"][None]); nca.reset(batch=N)
        if RANDOM_START:
            nca.set_state(m.corrupted_start(N, 1.0, rng))
        organ = np.zeros((N, T + 1))
        for t in range(T + 1):
            if t > 0:
                nca.step(rng, xi=m.XI if t <= 35 else xi)
            organ[:, t] = (m.cell_types(nca.c)[:, org] == 2).mean(1)
        res[f"loss_{xi}"] = loss_times(organ)
    np.savez(out, **res)
    print("done", path)


def main(tags):
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    jobs = []
    for tag in tags:
        for s in SEEDS:
            g = f"genome{tag}_s{s}.npz"; o = f"{CACHE}/tb{tag}_s{s}.npz"
            if os.path.exists(g) and not os.path.exists(o):
                jobs.append((g, o))
    ps = [subprocess.Popen([sys.executable, __file__, "eval", g, o], env=env, stdout=subprocess.DEVNULL) for g, o in jobs]
    for p in ps:
        p.wait()
    print(f"{'genome':18s} {'score@35':>8s} {'35-100':>7s} {'1400-1500':>9s} {'retention':>9s} {'organ@1500':>10s} "
          f"{'no-noise organ@1500':>19s} {'pinned':>6s} {'egg':>5s}   nudge kept at t=" + ",".join(map(str, T0)))
    holders = []
    for tag in tags:
        for s in SEEDS:
            f = f"{CACHE}/tb{tag}_s{s}.npz"
            if not os.path.exists(f):
                continue
            r = np.load(f); sc = r["score_noisy"]
            early, late = sc[:, 35:101].mean(), sc[:, -100:].mean()
            print(f"{tag + ' s' + str(s):18s} {sc[:, 35].mean():8.1f} {early:7.1f} {late:9.1f} {late / early:9.2f} "
                  f"{r['organ_noisy'][:, -1].mean():10.2f} {r['organ_quiet'][:, -1].mean():19.2f} {float(r['pinned']):6.2f} {float(r['egg_correct']) if 'egg_correct' in r.files else float('nan'):5.2f}   "
                  + " ".join(f"{v:5.2f}" for v in r["persist"]))
            if sc[:, 35].mean() >= 60 and early >= 0.95 * 64 and "loss_0.2" in r.files:   # grows and keeps it
                holders.append((f"{tag} s{s}", r))
    print("\nOrganisms that grow the organ and keep it through step 100: median organ lifetime (steps) vs noise")
    print(f"{'genome':18s}" + "".join(f"{'ξ=' + str(x):>9s}" for x in XIS) + "   slope of log T vs log ξ (drift: -2)")
    for lab, r in holders:
        Ts = np.array([np.median(r[f"loss_{x}"]) for x in XIS])
        ok = np.isfinite(Ts)
        slope = np.polyfit(np.log(np.array(XIS)[ok]), np.log(Ts[ok]), 1)[0] if ok.sum() >= 2 else np.nan
        print(f"{lab:18s}" + "".join(f"{v:9.0f}" if np.isfinite(v) else f"{'>1500':>9s}" for v in Ts) + f"   {slope:8.1f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        evaluate(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1:] or ["_g8r", "_g8r_mem"])
