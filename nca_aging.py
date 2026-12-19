"""
Minimal re-implementation of Pio-Lopez, Hartl & Levin (2025),
"Aging as a Loss of Goal-Directedness" (Adv. Sci. 12, e09872).

  1. A Neural Cellular Automaton (NCA) on a 16x16 grid, 4 channels per cell
     (3 cell-type logits + 1 hidden), Moore neighbourhood, fixed (zero) boundary.
     Each cell: sensor net per neighbour -> average -> small recurrent controller
     -> action a in [-1,1];  c <- clip(c + a + xi*N(0,1), -3, 3)       (Eq. 1)
     Cell type = argmax of the first 3 channels                          (Eq. 2)
  2. Genome = initial cell states (structural genes) + ANN weights (functional
     genes)                                                              (Eq. 3)
  3. Evolve with (separable) CMA-ES on the fitness of Eq. 5, evaluated ONLY over
     the t_D = 35 developmental steps.
  4. Run the evolved NCA, unchanged, for t_A = 1500 steps, 50 independent noise
     realisations -> Figure 4.

Usage:
  python3 nca_aging.py train      # evolve (writes genome.npz)
  python3 nca_aging.py figure4    # long-lifetime runs + figure4.png
"""
import os
import sys
import time
import numpy as np

# ----------------------------------------------------------------------------- config
# NCA_GRID=8: small test bed (8x8 grid: background ring, body, one central 2x2 organ)
GRID = int(os.environ.get("NCA_GRID", 16))
NX = NY = GRID
# Controls for the paper (extensions):
#   NCA_QUIET=1: one extra hidden channel in the cell state that receives NO noise (is a noise-free
#                channel alone enough, or does the goal record need to be separate from the state?)
#   NCA_SOFT=1:  no absorbing hard clip; instead a leak  c <- (1-LEAK) c + a + noise, so a saturated
#                action holds |c| near 3 but noise is never truncated at a boundary.
QUIET = os.environ.get("NCA_QUIET", "0") == "1"
SOFT = os.environ.get("NCA_SOFT", "0") == "1"
LEAK = 1.0 / 3.0
NG, NH = 3, int(os.environ.get("NCA_NH", 1)) + int(QUIET)  # cell-type channels, hidden (signal) channels
NC = NG + NH                # 4 channels
S = int(os.environ.get("NCA_S", 8))    # sensor embedding size
R = int(os.environ.get("NCA_R", 8))    # recurrent controller size
DIR = os.environ.get("NCA_DIR", "0") == "1"   # directional sensing: each of the 9 neighbourhood positions read separately (not averaged)
BALANCED = os.environ.get("NCA_BAL", "0") == "1"  # class-balanced training score (not in paper)
IOU = os.environ.get("NCA_IOU", "0") == "1"      # score = mean over types of overlap (intersection / union); not in paper
TAVG = os.environ.get("NCA_TAVG", "0") == "1"    # with NCA_TSEL=a,b: average the pattern score over every step a..b
XI = 0.125                  # state-update noise  (paper: xi_c = 0.125)
A_LIM, C_LIM = 1.0, 3.0     # action / state clipping (paper: [-1,1], [-3,3])
T_DEV = int(os.environ.get("NCA_TDEV", 35))   # selection time t_D (paper: 35)
# NCA_TSEL=lo,hi: score each rollout at its own random step drawn uniformly from lo..hi (instead of at
# T_DEV), so that a pattern that is correct at one fixed moment only ("timer") is not rewarded.
TSEL = tuple(int(v) for v in os.environ["NCA_TSEL"].split(",")) if "NCA_TSEL" in os.environ else None
T_LIFE = 1500               # lifetime t_A
R_T, R_S = float(os.environ.get("NCA_RT", 1.0)), 0.5   # Eq. 5 weights (aging paper gives none; Hartl et al. 2024 use r_T=0.25)
STAG = os.environ.get("NCA_STAG", "all")   # all: penalize every unchanged step (Eq. 5 as written); sub: only while the pattern is wrong
# Corrupted-start training (extension, not in the paper): every rollout starts from the clean
# face prepattern with a fraction START_P of cells replaced by random states; only weights evolve.
START_P = float(os.environ["NCA_START_P"]) if "NCA_START_P" in os.environ else None
N_REP = int(os.environ.get("NCA_NREP", 2))   # rollouts per fitness evaluation
# Test 5 (extension): a protected, noise-free, never-updated reference input to each cell's
# controller.  "prepattern": the cell's own initial state c0 (a frozen copy of the egg);
# "position": the cell's (x, y) coordinates in [-1, 1].  "none": the paper's model.
# "memory": a slow, noise-free running average of the cell's own state,
#   mem <- mem + MEM_EPS * (c - mem), initialised to the starting state; read only by that cell.
# "fading": an EXTERNAL goal signal, the target prepattern (same for every genome, not evolved), seen by each
#   cell for its own position; full strength until FADE0, ramps linearly to zero at FADE1, then gone for good.
REF = os.environ.get("NCA_REF", "none")
NREF = {"none": 0, "prepattern": NC, "position": 2, "updown": 1, "memory": NC, "fading": NC, "fadingmem": 2 * NC}[REF]
HAS_MEM = REF in ("memory", "fadingmem")   # fadingmem: fading signal + slow memory (memory starts as the egg)
FADE0 = int(os.environ.get("NCA_FADE0", 15))
FADE1 = int(os.environ.get("NCA_FADE1", 25))
# NCA_BLANK=1: the egg is blank (all cell states 0) and not evolved; only the network weights evolve.
BLANK = os.environ.get("NCA_BLANK", "0") == "1"
MEM_EPS = float(os.environ.get("NCA_MEM_EPS", 0.02))
MEM_XI = float(os.environ.get("NCA_MEM_XI", 0.0))
# Regeneration training (extension): in half of the rollouts one random organ is erased (state, memory
# and recurrent memory set to a face-type state) at a random step in [REGEN_T0, REGEN_T1].
REGEN = os.environ.get("NCA_REGEN", "0") == "1"
REGEN_T0, REGEN_T1 = 10, 20   # noise on the memory itself (trade-off test)


def smiley():
    """16x16 target: 0 = background, 1 = face, 2 = organs (eyes + mouth)."""
    y, x = np.mgrid[0:NY, 0:NX]
    t = np.zeros((NY, NX), int)
    t[(x - 7.5) ** 2 + (y - 7.5) ** 2 <= 6.8 ** 2] = 1
    t[4:6, 4:6] = 2          # left eye
    t[4:6, 10:12] = 2        # right eye
    t[10, 5:11] = 2          # mouth
    t[9, 4] = t[9, 11] = 2   # mouth corners
    return t


def small():
    """8x8 target: background ring, body, and organs: one central 2x2 organ (default), or with
    NCA_T8=two, two 2x2 organs placed off-centre on a diagonal (harder: no central symmetry)."""
    t = np.zeros((NY, NX), int)
    t[1:-1, 1:-1] = 1
    if os.environ.get("NCA_T8", "one") == "two":
        t[2:4, 2:4] = 2
        t[4:6, 4:6] = 2
    else:
        t[3:5, 3:5] = 2
    return t


TARGET = smiley() if GRID == 16 else small()
N_CELLS = NX * NY
# clean prepattern: +1 on the target type's logit, -1 on the others, hidden channel 0
PREPATTERN = np.concatenate([np.where(np.eye(NG)[TARGET] > 0, 1.0, -1.0),
                             np.zeros((NY, NX, NH))], -1).astype(np.float32)


def corrupted_start(n, p, rng):
    """n copies of the prepattern; each cell replaced w.p. p by a random state U(-1,1)^NC."""
    c = np.repeat(PREPATTERN[None], n, 0)
    mask = rng.random((n, NY, NX)) < p
    c[mask] = rng.uniform(-1, 1, (int(mask.sum()), NC)).astype(np.float32)
    return c
ORGANS = {"organ": TARGET == 2} if GRID != 16 else {  # masks used to colour-code / count organ loss
    "left eye": np.zeros_like(TARGET, bool), "right eye": np.zeros_like(TARGET, bool),
    "mouth": np.zeros_like(TARGET, bool)}
if GRID == 16:
    ORGANS["left eye"][4:6, 4:6] = True
    ORGANS["right eye"][4:6, 10:12] = True
    ORGANS["mouth"][9:11] = TARGET[9:11] == 2

# ----------------------------------------------------------------------------- genome layout
SHAPES = {
    "c0": (NY, NX, NC),               # structural genes: initial cell states
    "Ws": (NC, S), "bs": (S,),        # sensor
    "Wr": (9 * S if DIR else S, R), "Ur": (R, R), "br": (R,),   # recurrent controller (GRN-like)
    "Wo": (R, NC), "bo": (NC,),       # action read-out
}
if NREF:
    SHAPES["Wq"] = (NREF, R)          # reference input -> controller (Test 5 only)
SIZES = {k: int(np.prod(v)) for k, v in SHAPES.items()}
N_PARAMS = sum(SIZES.values())


def unpack(G):
    """G: (P, N_PARAMS) -> dict of (P, *shape) arrays."""
    out, i = {}, 0
    for k, shp in SHAPES.items():
        out[k] = G[:, i:i + SIZES[k]].reshape((G.shape[0],) + shp)
        i += SIZES[k]
    return out


# ----------------------------------------------------------------------------- NCA dynamics
class NCA:
    def __init__(self, G):
        self.p = unpack(np.atleast_2d(G).astype(np.float32))
        self.P = self.p["c0"].shape[0]
        self.ref_on = True               # set False to ablate the reference input
        self.mem_xi = MEM_XI             # memory noise; can be overridden per instance

    def reset(self, batch=None):
        """batch: number of independent copies per genome (for lifetime runs)."""
        c = self.p["c0"]
        if batch is not None:            # one genome, many noise realisations
            c = np.repeat(c[:1], batch, 0)
        return self.set_state(c.copy())

    def set_state(self, c):
        """(re)start from cell states c: wipes recurrent memory and resets the slow memory"""
        self.c = c
        self.t = 0                                   # time since (re)start; drives the fading signal
        self.r = np.zeros(c.shape[:3] + (R,), np.float32)
        if HAS_MEM:
            self.mem = c.copy()
        return self.c

    def reference(self):
        """protected reference input (n, NY, NX, NREF); never noised, never updated"""
        n = self.c.shape[0]
        if REF == "prepattern":
            return self._w("c0")
        if REF == "memory":
            return self.mem
        if REF in ("fading", "fadingmem"):
            f = float(np.clip((FADE1 - self.t) / max(FADE1 - FADE0, 1), 0.0, 1.0))
            sig = np.broadcast_to(f * PREPATTERN.astype(np.float32), (n,) + PREPATTERN.shape)
            return sig if REF == "fading" else np.concatenate([sig, self.mem], -1)
        y, x = np.mgrid[0:NY, 0:NX]
        if REF == "updown":      # a fixed top-to-bottom gradient, -1 at the top row, +1 at the bottom row
            return np.broadcast_to((y / (NY - 1) * 2 - 1).astype(np.float32)[None, :, :, None], (n, NY, NX, 1))
        pos = np.stack([x / (NX - 1) * 2 - 1, y / (NY - 1) * 2 - 1], -1).astype(np.float32)
        return np.broadcast_to(pos, (n, NY, NX, 2))

    def _w(self, k):
        w = self.p[k]
        return w if w.shape[0] == self.c.shape[0] else np.repeat(w[:1], self.c.shape[0], 0)

    def step(self, rng, xi=XI):
        c = self.c
        Ws, bs = self._w("Ws"), self._w("bs")
        # sensor embedding of every cell, and of the zero-state boundary wall
        E = np.tanh(np.einsum("pyxc,pcs->pyxs", c, Ws) + bs[:, None, None, :])
        wall = np.tanh(bs)[:, None, None, :]
        Ep = np.pad(E, ((0, 0), (1, 1), (1, 1), (0, 0)))
        Ep[:, 0, :, :] = wall[:, 0]
        Ep[:, -1, :, :] = wall[:, 0]
        Ep[:, :, 0, :] = wall[:, 0]
        Ep[:, :, -1, :] = wall[:, 0]
        if DIR:
            s = np.concatenate([Ep[:, dy:dy + NY, dx:dx + NX] for dy in range(3) for dx in range(3)], -1)
        else:
            s = sum(Ep[:, dy:dy + NY, dx:dx + NX] for dy in range(3) for dx in range(3)) / 9.0
        # recurrent controller (internal memory r = "working memory" of the cell)
        pre = (np.einsum("pyxs,psr->pyxr", s, self._w("Wr"))
               + np.einsum("pyxq,pqr->pyxr", self.r, self._w("Ur"))
               + self._w("br")[:, None, None, :])
        if NREF and self.ref_on:
            pre = pre + np.einsum("pyxk,pkr->pyxr", self.reference(), self._w("Wq"))
        self.r = np.tanh(pre)
        a = np.einsum("pyxr,prc->pyxc", self.r, self._w("Wo")) + self._w("bo")[:, None, None, :]
        a = np.clip(a, -A_LIM, A_LIM)
        noise = xi * rng.standard_normal(c.shape).astype(np.float32)
        self.t += 1
        if QUIET:
            noise[..., -1] = 0.0                                        # the quiet channel
        if SOFT:
            self.c = np.clip((1 - LEAK) * c + a + noise, -10.0, 10.0)   # leak; wide clip never binds
        else:
            self.c = np.clip(c + a + noise, -C_LIM, C_LIM)             # Eq. 1
        if HAS_MEM:
            self.mem = self.mem + MEM_EPS * (self.c - self.mem)
            if self.mem_xi > 0:
                self.mem = self.mem + self.mem_xi * rng.standard_normal(self.mem.shape).astype(np.float32)
        return self.c


TIES = os.environ.get("NCA_TIES", "first")   # first: numpy argmax (ties -> lowest index); wrong: a tie gives no type (-1)


def cell_types(c):
    g = np.argmax(c[..., :NG], axis=-1)                                 # Eq. 2
    if TIES == "wrong":
        s = np.sort(c[..., :NG], axis=-1)
        g = np.where(s[..., -1] - s[..., -2] < 1e-3, -1, g)             # an exact tie between the top two is no type
    return g


def pattern_score(types):
    """Per-step score 2*n_G - N  (first term of Eq. 5). Max = 256."""
    n_g = (types == TARGET).reshape(types.shape[0], -1).sum(1)
    return 2 * n_g - N_CELLS


def pattern_value(g):
    """Per-step pattern score on the same scale as 2*n_G - N (-256..256): plain, class-balanced or overlap."""
    if IOU:      # mean over types of |cells that are k and should be k| / |cells that are k or should be k|
        t = TARGET[None]
        iou = [((g == k) & (t == k)).sum((1, 2)) / ((g == k) | (t == k)).sum((1, 2)) for k in range(NG)]
        return 2 * N_CELLS * np.mean(iou, axis=0) - N_CELLS
    if BALANCED:   # mean per-class accuracy
        acc = np.mean([(g[:, TARGET == k] == k).mean(1) for k in range(NG)], axis=0)
        return 2 * N_CELLS * acc - N_CELLS
    return pattern_score(g)


# ----------------------------------------------------------------------------- fitness (Eq. 5)
def fitness(G, rng, n_rep=None, start_p=None):
    n_rep = n_rep or N_REP
    start_p = START_P if start_p is None else start_p
    P = G.shape[0]
    Gr = np.repeat(G, n_rep, 0)
    nca = NCA(Gr)
    nca.reset()
    if start_p is not None:
        nca.set_state(corrupted_start(len(Gr), start_p, rng))
    if REGEN:
        n = len(Gr)
        hit = np.arange(n) % 2 == 1                                   # every other rollout is damaged
        t_hit = rng.integers(REGEN_T0, REGEN_T1 + 1, n)
        organ_masks = np.stack(list(ORGANS.values()))                  # (3, NY, NX)
        which = organ_masks[rng.integers(0, 3, n)]                     # (n, NY, NX)
        face_state = PREPATTERN[TARGET == 1][0]
    prev = cell_types(nca.c)
    n_T = np.zeros(len(Gr))
    n_S = np.zeros(len(Gr))
    if TSEL is not None:
        t_sel = rng.integers(TSEL[0], TSEL[1] + 1, len(Gr))
        final = prev.copy()
    t_end = T_DEV if TSEL is None else TSEL[1]
    pat_sum, pat_n = np.zeros(len(Gr)), 0
    for t in range(1, t_end + 1):
        nca.step(rng)
        if REGEN:
            sel = hit & (t_hit == t)
            if sel.any():
                msk = which & sel[:, None, None]
                nca.c[msk] = face_state
                nca.r[msk] = 0.0
                if HAS_MEM:
                    nca.mem[msk] = face_state
        g = cell_types(nca.c)
        live = np.ones(len(Gr), bool) if (TSEL is None or TAVG) else (t <= t_sel)
        n_T += (g == TARGET).all(axis=(1, 2)) & live
        still = (g == prev).all(axis=(1, 2)) & live
        n_S += still if STAG == "all" else still & ~(g == TARGET).all(axis=(1, 2))
        if TSEL is not None:
            final[t_sel == t] = g[t_sel == t]
        if TAVG and t >= TSEL[0]:
            pat_sum += pattern_value(g); pat_n += 1
        prev = g
    if TSEL is not None:
        prev = final
    pat = pat_sum / pat_n if TAVG else pattern_value(prev)
    f = pat + R_T * n_T - R_S * n_S
    return f.reshape(P, n_rep).mean(1)


# ----------------------------------------------------------------------------- sep-CMA-ES
def sep_cma_es(f, x0, sigma0, popsize, gens, rng, log_every=25):
    n = len(x0)
    lam, mu = popsize, popsize // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum()
    mueff = 1 / (w ** 2).sum()
    cc = 4 / (n + 4)
    cs = (mueff + 2) / (n + mueff + 3)
    c1 = 2 / ((n + 1.3) ** 2 + mueff) * (n + 2) / 3
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff) * (n + 2) / 3)
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
    m, sigma, D2 = x0.copy(), sigma0, np.ones(n)
    pc, ps = np.zeros(n), np.zeros(n)
    best_x, best_f = m.copy(), -np.inf
    t0 = time.time()
    for g in range(gens):
        z = rng.standard_normal((lam, n))
        y = z * np.sqrt(D2)
        X = m + sigma * y
        F = f(X)
        assert np.isfinite(F).all() and np.isfinite(X).all()
        idx = np.argsort(-F)[:mu]
        if F[idx[0]] > best_f:
            best_f, best_x = F[idx[0]], X[idx[0]].copy()
        y_w = w @ y[idx]
        m = m + sigma * y_w
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (w @ z[idx])
        hs = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (g + 1))) < (1.4 + 2 / (n + 1)) * chiN
        pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * mueff) * y_w
        D2 = (1 - c1 - cmu) * D2 + c1 * pc ** 2 + cmu * (w @ y[idx] ** 2)
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
        if g % log_every == 0 or g == gens - 1:
            print(f"gen {g:5d}  best {F.max():7.1f}  mean {F.mean():7.1f}  "
                  f"elite-so-far {best_f:7.1f}  sigma {sigma:.3f}  [{time.time()-t0:5.0f}s]",
                  flush=True)
    return best_x, m


def train(seed=0, gens=3000, popsize=64, out="genome.npz"):
    rng = np.random.default_rng(seed)
    x0 = 0.1 * rng.standard_normal(N_PARAMS)
    if os.environ.get("NCA_INIT") == "prepattern":
        # start the search with the structural genes (initial cell states) at a rough
        # prepattern of the target (+1 on the target type's logit, -1 elsewhere)
        c0 = np.where(np.eye(NG)[TARGET] > 0, 1.0, -1.0)
        c0 = np.concatenate([c0, np.zeros((NY, NX, NH))], -1)
        x0[:SIZES["c0"]] = c0.ravel() + 0.1 * rng.standard_normal(SIZES["c0"])
    sigma0 = float(os.environ.get("NCA_SIGMA", 0.3))
    if os.environ.get("NCA_INIT_GENOME"):   # staged evolution: start the search at an evolved genome
        x0 = np.load(os.environ["NCA_INIT_GENOME"])["G"].astype(np.float64).copy()
        assert len(x0) == N_PARAMS, (len(x0), N_PARAMS)
    if BLANK:   # blank egg (zeros), not a gene: optimise only the network weights
        nS = SIZES["c0"]
        full = lambda W: np.concatenate([np.zeros((len(W), nS)), W], 1)
        best_x, mean_x = sep_cma_es(lambda W: fitness(full(W), rng), x0[nS:], sigma0, popsize, gens, rng)
        cand = full(np.stack([best_x, mean_x]))
    elif START_P is None:
        best_x, mean_x = sep_cma_es(lambda X: fitness(X, rng), x0, 0.3, popsize, gens, rng)
        cand = np.stack([best_x, mean_x])
    else:   # start is not a gene: optimise only the functional genes (network weights)
        nS = SIZES["c0"]
        full = lambda W: np.concatenate([np.repeat(PREPATTERN.reshape(1, -1), len(W), 0), W], 1)
        best_x, mean_x = sep_cma_es(lambda W: fitness(full(W), rng), x0[nS:], 0.3,
                                    popsize, gens, rng)
        cand = full(np.stack([best_x, mean_x]))
    # pick whichever of (elite, distribution mean) is better on fresh noise
    f = fitness(cand, np.random.default_rng(seed + 1000), n_rep=50)
    G = cand[np.argmax(f)]
    print(f"final dev. fitness (50 reps): elite {f[0]:.1f}  mean {f[1]:.1f}")
    np.savez(out, G=G, seed=seed, S=S, R=R, balanced=BALANCED, ref=REF, mem_eps=MEM_EPS, mem_xi=MEM_XI, regen=REGEN, grid=GRID, t8=os.environ.get("NCA_T8", "one"), quiet=QUIET, soft=SOFT, tsel=np.array(TSEL if TSEL else (T_DEV, T_DEV)), t_dev=T_DEV, fade0=FADE0, fade1=FADE1, blank=BLANK, r_t=R_T, stag=STAG, ties=TIES, dir=DIR, nh=NH, iou=IOU, tavg=TAVG, init_genome=os.environ.get('NCA_INIT_GENOME', ''),
             start_p=np.nan if START_P is None else START_P)
    return G


# ----------------------------------------------------------------------------- lifetime runs
def lifetime(G, n_runs=50, T=T_LIFE, seed=123, snap_times=(), start_p=None):
    rng = np.random.default_rng(seed)
    nca = NCA(G[None])
    nca.reset(batch=n_runs)
    if start_p is not None:          # each run gets its own corrupted start
        nca.set_state(corrupted_start(n_runs, start_p, rng))
    scores = np.zeros((n_runs, T + 1))
    organs = {k: np.zeros((n_runs, T + 1)) for k in ORGANS}
    snaps = {}
    for t in range(T + 1):
        if t > 0:
            nca.step(rng)
        g = cell_types(nca.c)
        scores[:, t] = pattern_score(g)
        for k, msk in ORGANS.items():
            organs[k][:, t] = (g[:, msk] == TARGET[msk]).mean(1)
        if t in snap_times:
            snaps[t] = g.copy()
    return scores, organs, snaps


# Apple-Accelerate numpy builds emit spurious FP warnings in matmul; values are checked above.
np.seterr(all="ignore")

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "train":
        seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        gens = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
        tag = os.environ.get("NCA_TAG", "")
        train(seed=seed, gens=gens, popsize=int(os.environ.get("NCA_POP", 64)), out=f"genome{tag}_s{seed}.npz")
    elif cmd == "figure4":
        from figure4 import main
        main(sys.argv[2] if len(sys.argv) > 2 else "genome.npz")
