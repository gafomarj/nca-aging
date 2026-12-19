"""Do locked organisms decline by rare, permanent, sudden flips of single cells?

Each organism: 20 lives at each noise level xi (development at 0.125 for 100 steps, then xi), recorded every
10 steps.  A cell "flips" when its type differs from its type at step 100; it "returns" if it later gets that
type back.  For every flip we record the cell's margin for its original type 10, 50 and 100 steps earlier
(sudden flip: still near the maximum of 6 just before; gradual loss: already low).

  python3 flips.py eval <genome.npz> <out.npz> <T> <xi,xi,...>
  python3 flips.py                    # run all, then flips.png
"""
import os
import subprocess
import sys
import time

import numpy as np

R, EVERY, T0 = 20, 10, 100
LOCKED = ([f"genome_mem0.02_s{s}.npz" for s in range(30, 40)] + [f"genome_fade_L30_s{s}.npz" for s in range(30, 35)])
CONTROLS = [f"genome_pre_s{s}.npz" for s in (32, 33, 34, 35, 37, 39)]
XIS = [0.125, 0.25, 0.4, 0.6, 0.8]
CACHE = "paper_cache"


def evaluate(path, out, T, xis):
    from map_territory import set_env
    d = np.load(path); set_env(d)
    if "g8" in path:
        os.environ["NCA_GRID"] = "8"
    import nca_aging as m
    G = d["G"]
    nx = len(xis); B = nx * R
    xi_post = np.repeat(np.array(xis, np.float32), R)[:, None, None, None]
    rng = np.random.default_rng(11)
    n = m.NCA(G[None]); n.reset(batch=B)
    if "start_p" in d.files and np.isfinite(d["start_p"]):          # trained from random starting states
        n.set_state(m.corrupted_start(B, float(d["start_p"]), rng))
    for t in range(T0):
        n.step(rng)
    ref = m.cell_types(n.c)                                        # (B, NY, NX) type at step 100
    onehot = np.eye(3, dtype=bool)[ref]                            # (B, NY, NX, 3)

    def own_margin(c):
        own = np.where(onehot, c[..., :3], -np.inf).max(-1)
        oth = np.where(onehot, -np.inf, c[..., :3]).max(-1)
        return own - oth

    hist = [own_margin(n.c)] * 11                                  # ring of last 11 snapshots (100 steps)
    wrong_prev = np.zeros_like(ref, bool)
    flips = np.zeros(B, int); returns = np.zeros(B, int)
    pre = {10: [], 50: [], 100: []}; pre_xi = []; pre_type = []
    times = []; wrong_curve = []; organ_curve = []
    for t in range(T0 + 1, T + 1):
        n.step(rng, xi=xi_post)
        if t % EVERY:
            continue
        g = m.cell_types(n.c)
        wrong = g != ref
        new = wrong & ~wrong_prev
        back = ~wrong & wrong_prev
        flips += new.sum((1, 2)); returns += back.sum((1, 2))
        if new.any():
            b, y, x = np.nonzero(new)
            for k, lag in ((10, 1), (50, 5), (100, 10)):
                pre[k].extend(hist[-lag][b, y, x])          # hist[-1] is 10 steps before now
            pre_xi.extend(xi_post[b, 0, 0, 0]); pre_type.extend(ref[b, y, x])
        hist = hist[1:] + [own_margin(n.c)]
        wrong_prev = wrong
        times.append(t)
        wrong_curve.append(wrong.reshape(nx, R, -1).sum(-1).mean(1))                       # (nx,)
        organ_curve.append(((g == 2) & (ref == 2)).reshape(nx, R, -1).sum(-1).mean(1)
                           / max((ref[0] == 2).sum(), 1))
    np.savez(out, xis=np.array(xis), T=T, times=np.array(times), wrong=np.array(wrong_curve),
             organs=np.array(organ_curve), flips=flips.reshape(nx, R), returns=returns.reshape(nx, R),
             pre10=np.array(pre[10]), pre50=np.array(pre[50]), pre100=np.array(pre[100]),
             pre_xi=np.array(pre_xi), pre_type=np.array(pre_type),
             adult_correct=(ref == m.TARGET).mean())
    print("done", path, "flips", flips.reshape(nx, R).sum(1), "returns", returns.reshape(nx, R).sum(1))


TESTBED = [f"genome_g8t_s{s}.npz" for s in range(60, 80)]
NOISYMEM = [f"genome_mem0.02_mxi{x}_s{s}.npz" for x in ("0.125", "0.25", "0.5", "1.0") for s in range(30, 40)]


def main():
    os.makedirs(CACHE, exist_ok=True)
    jobs = [(f, f"{CACHE}/flips_{f}", 20000, [0.125, 0.25]) for f in NOISYMEM] + \
           [(f, f"{CACHE}/flips_{f}", 20000, XIS) for f in TESTBED] + [(f, f"{CACHE}/flips_{f}", 20000, XIS) for f in LOCKED] + \
           [(f, f"{CACHE}/flips_{f}", 3000, [0.125]) for f in CONTROLS]
    running = []
    for f, out, T, xis in jobs:
        if os.path.exists(out) or not os.path.exists(f):
            continue
        while len([p for p in running if p.poll() is None]) >= 12:
            time.sleep(1)
        running.append(subprocess.Popen([sys.executable, __file__, "eval", f, out, str(T), ",".join(map(str, xis))]))
    for p in running:
        p.wait()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        evaluate(sys.argv[2], sys.argv[3], int(sys.argv[4]), [float(x) for x in sys.argv[5].split(",")])
    else:
        main()
