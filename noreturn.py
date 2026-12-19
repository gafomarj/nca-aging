"""When does the map get overwritten?  Point-of-no-return test on control genomes.

For each genome: 50 noisy lifetimes (xi = 0.125). Every 10 steps the full tissue state (cell states c and
recurrent memories r) is saved. From every snapshot the run is continued for 300 steps WITHOUT noise; since
the noise-free adult dynamics settle on a fixed attractor, this asks which attractor the tissue is in at that
moment. For each organ that is eventually lost:
  t_visible   first snapshot after which the organ is no longer visible (< 50% of its cells organ-type)
  t_commit    first snapshot after which noise-free continuation no longer restores it (point of no return)
  lead        t_visible - t_commit  (> 0: the tissue had already "decided" before the loss was visible)

  python3 noreturn.py eval <genome.npz> <out.npz>
  python3 noreturn.py                 # all solved control genomes, table + noreturn.png
"""
import os
import subprocess
import sys

import numpy as np

N_RUNS, T, EVERY, T_RELAX = 50, 1500, 10, 300
GENOMES = [f"genome{os.environ.get('NR_TAG', '_pre')}_s{s}.npz" for s in range(30, 40)]
CACHE = "paper_cache"


def evaluate(path, out):
    import nca_aging as m
    G = np.load(path)["G"]
    rng = np.random.default_rng(7)
    nca = m.NCA(G[None]); nca.reset(batch=N_RUNS)
    snaps_c, snaps_r, times = [], [], []
    for t in range(1, T + 1):
        nca.step(rng)
        if t % EVERY == 0 and t >= 30:
            snaps_c.append(nca.c.copy()); snaps_r.append(nca.r.copy()); times.append(t)
    S = len(times)
    C = np.stack(snaps_c)                                         # (S, runs, 16, 16, 4)
    organs = list(m.ORGANS)
    vis = np.stack([(m.cell_types(C)[..., m.ORGANS[k]] == 2).mean(-1) for k in organs], -1)  # (S, runs, 3)
    margin = np.stack([(C[..., 2] - np.maximum(C[..., 0], C[..., 1]))[..., m.ORGANS[k]].mean(-1)
                       for k in organs], -1)
    relax = m.NCA(G[None]); relax.reset(batch=S * N_RUNS)
    relax.c = C.reshape((S * N_RUNS,) + C.shape[2:]).copy()
    relax.r = np.stack(snaps_r).reshape((S * N_RUNS,) + snaps_r[0].shape[1:]).copy()
    om = lambda c: np.stack([(c[..., 2] - np.maximum(c[..., 0], c[..., 1]))[..., m.ORGANS[k]].mean(-1)
                             for k in organs], -1).reshape((S, N_RUNS, 3))
    relax_margin = {}
    acc = 0
    for i in range(1, T_RELAX + 1):
        relax.step(rng, xi=0.0)
        if i > T_RELAX - 12:
            acc = acc + om(relax.c) / 12                         # average over one adult cycle
        if i in (12, 50, 100):
            relax_margin[i] = om(relax.c)
    relax_margin[T_RELAX] = acc
    g = m.cell_types(relax.c).reshape((S, N_RUNS, 16, 16))
    kept = np.stack([(g[..., m.ORGANS[k]] == 2).mean(-1) for k in organs], -1)              # (S, runs, 3)
    np.savez(out, times=np.array(times), visible=vis, kept=kept, margin=margin,
             **{f"relax_margin_{i}": v for i, v in relax_margin.items()})
    print("done", path)


def last_true(x):
    """index after the last True (len if the last entry is True, 0 if never True)"""
    idx = np.flatnonzero(x)
    return 0 if len(idx) == 0 else idx[-1] + 1


def analyse(d):
    times, vis, kept, margin = d["times"], d["visible"] >= 0.5, d["kept"] >= 0.5, d["margin"]
    rows = []
    for run in range(vis.shape[1]):
        for k in range(3):
            v, c = vis[:, run, k], kept[:, run, k]
            if not v[0] or v[-1] or not c[0]:          # only organs present early and lost by the end
                continue
            iv, ic = last_true(v), last_true(c)
            if iv >= len(times) or ic >= len(times):
                continue
            rows.append(dict(t_visible=times[iv], t_commit=times[ic],
                             frac_at_commit=d["visible"][ic, run, k],
                             margin_at_commit=margin[ic, run, k], margin_early=margin[:5, run, k].mean()))
    return rows


def main():
    os.makedirs(CACHE, exist_ok=True)
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    todo = [(g, f"{CACHE}/noreturn_{g}") for g in GENOMES if os.path.exists(g)]
    procs = [subprocess.Popen([sys.executable, __file__, "eval", g, o], env=env)
             for g, o in todo if not os.path.exists(o)]
    for p in procs:
        p.wait()
    allrows = {}
    for g, o in todo:
        d = np.load(o)
        allrows[g] = analyse(d)
    print(f"{'genome':22s} {'losses':>6s} {'median lead':>11s} {'lead>0':>7s} {'organ visible at commit':>24s} "
          f"{'margin early→commit':>20s}")
    for g, rows in allrows.items():
        if not rows:
            print(f"{g:22s} {0:>6d}"); continue
        lead = np.array([r["t_visible"] - r["t_commit"] for r in rows])
        print(f"{g:22s} {len(rows):>6d} {np.median(lead):>11.0f} {np.mean(lead > 0):>7.2f} "
              f"{np.median([r['frac_at_commit'] for r in rows]):>24.2f} "
              f"{np.median([r['margin_early'] for r in rows]):>9.2f} → {np.median([r['margin_at_commit'] for r in rows]):.2f}")
    print("\nNeutral drift: does an eroded organ margin recover without noise? (organs still present)")
    for g, o in todo:
        d = np.load(o)
        sel = (d["visible"] >= 0.5) & (d["kept"] >= 0.5)
        x = d["margin"][sel]
        if len(x) < 10:
            continue
        out = [f"{g:22s}"]
        for k in (12, 100):
            y = d[f"relax_margin_{k}"][sel]
            a, b = np.polyfit(x, y, 1)
            out.append(f"{k:3d} steps: slope {a:5.2f}, median |change| {np.median(np.abs(y - x)):.3f}")
        print("   ".join(out))
    np.save(f"{CACHE}/noreturn_rows.npy", allrows, allow_pickle=True)
    return allrows


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        evaluate(sys.argv[2], sys.argv[3])
    else:
        main()
