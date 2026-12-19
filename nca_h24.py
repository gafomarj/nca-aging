"""Faithful re-implementation of the NCA of Hartl, Risi & Levin (2024, Entropy 26:532; ref. [46] of
Pio-Lopez, Hartl & Levin 2025), as described in their Section 3, 4.1 and Appendices A, C, D.

  boundary   fixed: out-of-grid neighbour coordinates are clipped to the grid (edge cells see copies of
             edge cells; no wall)                                                         [App. C]
  sensory    4 -> 8 -> 8, tanh, applied to each of the 9 neighbourhood states, averaged    [App. A]
  controller RGRN, H = 3: h <- (1 - 0.75) h + 0.25 (U x + bU) + tanh(V h), iterated 3 times per step,
             output W h + bW (linear); R redundant copies, outputs averaged; 52 parameters per copy
  update     c <- clip(c + clip(a, -1, 1) + xi N(0,1), -3, 3); optional decision probability P_D
  fitness    (2 n_G - N) + r_T n_T - r_S n_S, r_T = 0.25, r_S = 0.5                         [Eq. 5]
  evolution  pycma CMA-ES, full covariance, mean 0, sigma 2^-4, no step-size adaptation,
             population 96, fitness = mean of 8 noisy developmental runs                     [App. D]
  genome     egg (initial cell states, evolved) + network weights                             [Eq. 3]
Values not given in Pio-Lopez et al. 2025 (R, population, generations, r_T, sigma) are taken from [46].

Settings (environment): H_TASK=flag8|smiley16, H_R (4), H_GENS (2000), H_POP (96), H_NE (8), H_XI (0.125)

  python3 nca_h24.py train <seed>          -> h24_<task>_R<R>_s<seed>.npz  (+ log on stdout)
"""
import os
import sys
import time

import numpy as np

TASK = os.environ.get("H_TASK", "flag8")
R = int(os.environ.get("H_R", 4))
GENS = int(os.environ.get("H_GENS", 2000))
POP = int(os.environ.get("H_POP", 96))
NE = int(os.environ.get("H_NE", 8))
XI = float(os.environ.get("H_XI", 0.125))
STAG = os.environ.get("H_STAG", "all")   # all: penalize every unchanged step (Eq. 5 as written); sub: only while the pattern is wrong
SIGMA0 = 2.0 ** -4
R_T, R_S = 0.25, 0.5
A_LIM, C_LIM = 1.0, 3.0
NG, NH = 3, 1
NC = NG + NH
S, H = 8, 3
TAU1, TAU2, N_ITER = 0.75, 0.25, 3


def czech_flag():
    """8x8 Czech flag: 0 = white (top), 1 = red (bottom), 2 = blue triangle on the left."""
    t = np.zeros((8, 8), int)
    t[4:] = 1
    for y in range(8):
        t[y, :min(y, 7 - y) + 1] = 2
    return t


def smiley16():
    """16x16 smiley of the aging paper (same as nca_aging.smiley): 0 background, 1 face, 2 organs."""
    y, x = np.mgrid[0:16, 0:16]
    t = np.zeros((16, 16), int)
    t[(x - 7.5) ** 2 + (y - 7.5) ** 2 <= 6.8 ** 2] = 1
    t[4:6, 4:6] = 2; t[4:6, 10:12] = 2; t[10, 5:11] = 2; t[9, 4] = t[9, 11] = 2
    return t


TARGET = czech_flag() if TASK == "flag8" else smiley16()
NY, NX = TARGET.shape
NCELL = NY * NX
T_DEV = 25 if TASK == "flag8" else 35

SHAPES = {"c0": (NY, NX, NC),
          "W1": (NC, 8), "b1": (8,), "W2": (8, S), "b2": (S,),               # sensory: 112 parameters
          "U": (R, S, H), "bU": (R, H), "V": (R, H, H), "W": (R, H, NC), "bW": (R, NC)}  # 52 per copy
SIZES = {k: int(np.prod(v)) for k, v in SHAPES.items()}
N_PARAMS = sum(SIZES.values())


def unpack(G):
    G = np.atleast_2d(G).astype(np.float32)
    out, i = {}, 0
    for k, shp in SHAPES.items():
        out[k] = G[:, i:i + SIZES[k]].reshape((len(G),) + shp); i += SIZES[k]
    return out


class NCA:
    """n independent organisms; parameters per organism (n may repeat one genome)."""

    def __init__(self, G):
        self.p = unpack(G)
        self.n = len(G)
        self.p_d = 1.0

    def reset(self):
        self.c = self.p["c0"].copy()
        self.h = np.zeros((self.n, R, NCELL, H), np.float32)
        # all R controller copies' input weights side by side, for one matrix product
        self.Uf = self.p["U"].transpose(0, 2, 1, 3).reshape(self.n, S, R * H)
        self.bUf = self.p["bU"].reshape(self.n, R * H)
        return self.c

    def step(self, rng, xi=XI):
        p, c, n = self.p, self.c, self.n
        cf = c.reshape(n, NCELL, NC)
        e = np.tanh(cf @ p["W1"] + p["b1"][:, None])
        e = np.tanh(e @ p["W2"] + p["b2"][:, None]).reshape(n, NY, NX, S)
        ep = np.pad(e, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")       # clipped coordinates
        sv = sum(ep[:, dy:dy + NY, dx:dx + NX] for dy in range(3) for dx in range(3)) / 9.0
        ux = (sv.reshape(n, NCELL, S) @ self.Uf + self.bUf[:, None]).reshape(n, NCELL, R, H).transpose(0, 2, 1, 3)
        h = self.h                                                          # (n, R, cells, H)
        for _ in range(N_ITER):
            h = (1 - TAU1) * h + TAU2 * ux + np.tanh(h @ p["V"])
        self.h = h
        a = (h @ p["W"] + p["bW"][:, :, None]).mean(1).reshape(n, NY, NX, NC)
        a = np.clip(a, -A_LIM, A_LIM)
        if self.p_d < 1:
            a = a * (rng.random((n, NY, NX, 1)) <= self.p_d)
        self.c = np.clip(c + a + xi * rng.standard_normal(c.shape).astype(np.float32), -C_LIM, C_LIM)
        return self.c


def types(c):
    return np.argmax(c[..., :NG], -1)


def pattern_score(g):
    return 2 * (g == TARGET).sum(axis=(-2, -1)) - NCELL


def fitness(X, rng):
    """Eq. 5, averaged over NE noisy developmental runs per genome."""
    Gr = np.repeat(np.asarray(X), NE, 0)
    nca = NCA(Gr); nca.reset()
    prev = types(nca.c)
    n_T = np.zeros(len(Gr)); n_S = np.zeros(len(Gr))
    for _ in range(T_DEV):
        nca.step(rng)
        g = types(nca.c)
        n_T += (g == TARGET).all(axis=(1, 2))
        still = (g == prev).all(axis=(1, 2))
        n_S += still if STAG == "all" else still & ~(g == TARGET).all(axis=(1, 2))
        prev = g
    f = pattern_score(prev) + R_T * n_T - R_S * n_S
    return f.reshape(len(X), NE).mean(1)


def train(seed, out):
    import cma
    rng = np.random.default_rng(seed)
    es = cma.CMAEvolutionStrategy(np.zeros(N_PARAMS), SIGMA0,
                                  {"popsize": POP, "AdaptSigma": False, "seed": seed + 1, "verbose": -9})
    best_f, best_x, t0 = -np.inf, None, time.time()
    for gen in range(GENS):
        X = np.array(es.ask())
        f = fitness(X, rng)
        es.tell(list(X), list(-f))
        if f.max() > best_f:
            best_f, best_x = f.max(), X[np.argmax(f)].copy()
        if gen % 25 == 0 or gen == GENS - 1:
            print(f"gen {gen:5d}  best {f.max():7.2f}  mean {f.mean():7.2f}  elite-so-far {best_f:7.2f}  "
                  f"[{time.time() - t0:6.0f}s]", flush=True)
    cand = np.stack([best_x, es.mean])
    fc = np.array([fitness(np.repeat(cand[i:i + 1], 6, 0), np.random.default_rng(seed + 99)).mean() for i in range(2)])
    G = cand[np.argmax(fc)]
    print(f"final dev. fitness (48 reps): elite {fc[0]:.2f}  mean {fc[1]:.2f}")
    np.savez(out, G=G, seed=seed, task=TASK, R=R, gens=GENS, pop=POP, ne=NE, xi=XI)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        seed = int(sys.argv[2])
        train(seed, f"h24_{TASK}_R{R}{'_sub' if STAG=='sub' else ''}_s{seed}.npz")
