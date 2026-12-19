"""Aging tests on organisms evolved with the faithful Hartl et al. (2024) model (nca_h24.py).

For each genome (own process, task read from the file):
  egg       fraction of cells whose type in the evolved egg (t = 0) is already correct; same for organ cells
  lifetime  50 lives x 1500 steps at noise 0.125; and the same lives with noise off after development
  nudge     at t0: the target-type number of every 'tracked' cell (smiley: organ cells; flag: all cells) is
            lowered by 0.5 in a copy; both copies continue 100 steps without noise; fraction of the nudge kept
  pinned    fraction of tracked cells whose target-type number sits at the +3 limit at t = 300
  noise     median time until the tracked cells are < 50% correct, at several noise levels after development
  python3 h24_analysis.py [files...]      (default: all h24_*.npz)   -> h24_table.txt
"""
import glob
import os
import subprocess
import sys

import numpy as np

CACHE = "paper_cache"
T, N = 1500, 50
T0 = [5, 10, 20, 35, 100, 300, 1000]
XIS = [0.06, 0.125, 0.2, 0.3]
DELTA, TAU = 0.5, 100


def evaluate(path, out):
    d = np.load(path)
    os.environ["H_TASK"] = str(d["task"]); os.environ["H_R"] = str(int(d["R"]))
    import nca_h24 as h
    track = (h.TARGET == 2) if h.TASK == "smiley16" else np.ones_like(h.TARGET, bool)
    onehot = np.eye(h.NG)[h.TARGET].astype(bool)                      # (Y, X, NG)

    def margin(c):                                                     # target logit - best other, tracked cells
        L = c[..., :h.NG]
        tl = (L * onehot).sum(-1)
        other = np.where(onehot, -np.inf, L).max(-1)
        return (tl - other)[:, track].mean(-1)

    def tracked_ok(c):
        return (h.types(c)[:, track] == h.TARGET[track]).mean(-1)

    G = d["G"][None]
    egg = h.types(h.unpack(G)["c0"])[0]
    res = {"egg_all": (egg == h.TARGET).mean(), "egg_tracked": (egg[track] == h.TARGET[track]).mean()}
    for xi_post, key in ((h.XI, "noisy"), (0.0, "quiet")):
        rng = np.random.default_rng(123)
        nca = h.NCA(np.repeat(G, N, 0)); nca.reset()
        score = np.zeros((N, T + 1)); ok = np.zeros((N, T + 1)); persist = []
        for t in range(T + 1):
            if t > 0:
                nca.step(rng, xi=h.XI if t <= h.T_DEV else xi_post)
            score[:, t] = h.pattern_score(h.types(nca.c)); ok[:, t] = tracked_ok(nca.c)
            if key == "noisy" and t in T0:
                tw = h.NCA(np.repeat(G, 2 * N, 0)); tw.reset()
                tw.c = np.concatenate([nca.c, nca.c]).copy(); tw.h = np.concatenate([nca.h, nca.h]).copy()
                lower = (onehot[None] & track[None, :, :, None])
                tw.c[N:, ..., :h.NG] -= DELTA * lower[0]
                acc = 0
                for i in range(TAU):
                    tw.step(rng, xi=0.0)
                    if i >= TAU - 12:
                        acc = acc + margin(tw.c) / 12
                persist.append(np.median((acc[:N] - acc[N:]) / DELTA))
            if key == "noisy" and t == 300:
                L = nca.c[..., :h.NG]
                res["pinned"] = ((L * onehot).sum(-1)[:, track] >= 2.99).mean()
        res[f"score_{key}"] = score; res[f"ok_{key}"] = ok
        if key == "noisy":
            res["persist"] = np.array(persist)
    for xi in XIS:
        rng = np.random.default_rng(7)
        nca = h.NCA(np.repeat(G, N, 0)); nca.reset()
        ok = np.zeros((N, T + 1))
        for t in range(T + 1):
            if t > 0:
                nca.step(rng, xi=h.XI if t <= h.T_DEV else xi)
            ok[:, t] = tracked_ok(nca.c)
        k = np.ones(25)
        sm = np.apply_along_axis(lambda x: np.convolve(x, k, "same") / np.convolve(np.ones_like(x), k, "same"), 1, ok)
        lt = [h.T_DEV + 1 + np.flatnonzero(r[h.T_DEV + 1:] < 0.5)[0] if (r[h.T_DEV + 1:] < 0.5).any() else np.inf
              for r in sm]
        res[f"life_{xi}"] = np.array(lt)
    res["t_dev"] = h.T_DEV; res["ncell"] = h.NCELL
    np.savez(out, **res)
    print("done", path)


def main(files):
    os.makedirs(CACHE, exist_ok=True)
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    jobs = [(f, f"{CACHE}/an_{os.path.basename(f)}") for f in files]
    todo = [j for j in jobs if not os.path.exists(j[1])]
    for i in range(0, len(todo), 12):
        ps = [subprocess.Popen([sys.executable, __file__, "eval", f, o], env=env, stdout=subprocess.DEVNULL)
              for f, o in todo[i:i + 12]]
        for p in ps:
            p.wait()
    lines = []
    say = lambda x: (print(x), lines.append(x))
    say(f"{'genome':24s} {'egg ok':>6s} {'egg trk':>7s} {'dev':>6s} {'35-100':>7s} {'1400-1500':>9s} {'trk@1500':>8s} "
        f"{'trk@1500 no noise':>17s} {'pinned':>6s}  nudge kept at t={','.join(map(str, T0))}   "
        f"median life (tracked<50%) at ξ={XIS}")
    for f, o in jobs:
        if not os.path.exists(o):
            continue
        r = np.load(o); sc = r["score_noisy"]; n = int(r["ncell"]); td = int(r["t_dev"])
        lives = ["∞" if not np.isfinite(np.median(r[f"life_{x}"])) else f"{np.median(r[f'life_{x}']):.0f}" for x in XIS]
        say(f"{os.path.basename(f)[:-4]:24s} {float(r['egg_all']):6.2f} {float(r['egg_tracked']):7.2f} "
            f"{sc[:, td].mean() / n:6.2f} {sc[:, 35:101].mean() / n:7.2f} {sc[:, -100:].mean() / n:9.2f} "
            f"{r['ok_noisy'][:, -1].mean():8.2f} {r['ok_quiet'][:, -1].mean():17.2f} {float(r['pinned']):6.2f}  "
            + " ".join(f"{v:5.2f}" for v in r["persist"]) + "   " + " ".join(f"{x:>5s}" for x in lives))
    open("h24_table.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        evaluate(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1:] or sorted(glob.glob("h24_*.npz")))
