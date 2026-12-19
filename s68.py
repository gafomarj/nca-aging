"""Dissect a non-ageing organism (8x8, blank egg, no memory, scored over steps 40-150).
   python3 s68.py <genome.npz> <out.npz>
Tests: adult state anatomy; damage and regrowth; which variables carry identity;
noise tolerance; other grid sizes."""
import os, sys, numpy as np
from map_territory import set_env
d = np.load(sys.argv[1]); set_env(d)
import nca_aging as m

B, T_ADULT = 50, 200
rng = np.random.default_rng(7)
out = {}


def adult(batch=B, seed=0):
    n = m.NCA(d["G"][None]); n.reset(batch=batch); r = np.random.default_rng(seed)
    for _ in range(T_ADULT):
        n.step(r)
    return n, r


def correct(n):
    return (m.cell_types(n.c) == m.TARGET).mean((1, 2))


def organ(n):
    g = m.cell_types(n.c); o = m.TARGET == 2
    return ((g == 2) & o).sum((1, 2)) / o.sum()


# 1. adult anatomy --------------------------------------------------------------------
n, r = adult()
for k in range(3):
    sel = m.TARGET == k
    out[f"c_mean_{k}"] = n.c[:, sel].mean((0, 1))        # 4 state numbers
    out[f"r_mean_{k}"] = n.r[:, sel].mean((0, 1))        # 8 internal numbers
    out[f"c_sd_{k}"] = n.c[:, sel].std((0, 1))
out["frac_at_limit"] = (np.abs(n.c[..., :3]) > 2.99).mean()
c0 = n.c.copy()
for _ in range(200):
    n.step(r, xi=0.0)
c1 = n.c.copy(); n.step(r, xi=0.0)
out["fixed_point_change"] = np.abs(n.c - c1).max()       # 0 means a fixed point
out["noise_free_correct"] = correct(n).mean()

# 2. damage and regrowth ----------------------------------------------------------------
O = m.TARGET == 2; BODY = m.TARGET == 1
yy, xx = np.mgrid[0:m.NY, 0:m.NX]
left = xx < m.NX // 2
extra = np.zeros_like(O); extra[2:4, 2:4] = True        # a 2x2 patch of body in the corner of the body
state_of = {k: np.array([3.0 if j == k else -3.0 for j in range(3)] + [0.0], np.float32) for k in range(3)}
DAMAGE = ["organ wiped", "organ made body", "left half wiped", "all wiped", "all scrambled", "extra organ"]
T_REC = 300
SNAP = [0, 1, 2, 3, 5, 10, 20, 50, 300]
for name in DAMAGE:
    n, r = adult(seed=1)
    if name == "organ wiped":
        n.c[:, O] = 0; n.r[:, O] = 0
    elif name == "organ made body":
        n.c[:, O] = state_of[1]; n.r[:, O] = 0
    elif name == "left half wiped":
        n.c[:, left] = 0; n.r[:, left] = 0
    elif name == "all wiped":
        n.c[:] = 0; n.r[:] = 0
    elif name == "all scrambled":
        n.c[:] = rng.uniform(-3, 3, n.c.shape); n.r[:] = rng.uniform(-1, 1, n.r.shape)
    elif name == "extra organ":
        n.c[:, extra] = state_of[2]
    cur, snaps = [], []
    for t in range(T_REC + 1):
        if t:
            n.step(r)
        cur.append(correct(n))
        if t in SNAP:
            snaps.append(m.cell_types(n.c)[0])
    out[f"dmg_{name}"] = np.array(cur)
    out[f"dmg_snap_{name}"] = np.array(snaps)
out["dmg_snap_times"] = np.array(SNAP)

# 3. which variables carry identity (adult, noise-free relaxation of 100 steps) --------
ABL = ["internal numbers wiped", "signal wiped", "type numbers wiped", "type numbers flipped to body"]
for name in ABL:
    n, r = adult(seed=2)
    if name == "internal numbers wiped":
        n.r[:] = 0
    elif name == "signal wiped":
        n.c[..., 3] = 0
    elif name == "type numbers wiped":
        n.c[..., :3] = 0
    elif name == "type numbers flipped to body":
        n.c[:, O, :3] = state_of[1][:3]
    cur = []
    for t in range(101):
        if t:
            n.step(r, xi=0.0)
        cur.append(correct(n))
    out[f"abl_{name}"] = np.array(cur)

# 4. noise tolerance --------------------------------------------------------------------
XIS = np.array([0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
T_N = 3000
cor_end, org_end, org_curve = [], [], []
for xi in XIS:
    n, r = adult(batch=20, seed=3)
    oc = []
    for t in range(T_N):
        n.step(r, xi=float(xi))
        if t % 10 == 0:
            oc.append(organ(n).mean())
    cor_end.append(correct(n).mean()); org_end.append(organ(n).mean()); org_curve.append(oc)
out["xis"], out["noise_correct"], out["noise_organ"], out["noise_organ_curve"] = XIS, np.array(cor_end), np.array(org_end), np.array(org_curve)

# 5. other grid sizes (blank egg, 300 steps, noise 0.125) --------------------------------
SIZES = [int(v) for v in os.environ.get("DISSECT_SIZES", "5,6,7,8,10,12,16").split(",")]
G = d["G"][None]
for S in SIZES:
    m.NY = m.NX = S
    p = m.unpack(G.astype(np.float32))
    n = m.NCA(G); n.set_state(np.zeros((4, S, S, m.NC), np.float32)); r = np.random.default_rng(4)
    for t in range(300):
        n.step(r)
    out[f"grid_{S}"] = m.cell_types(n.c)
out["sizes"] = np.array(SIZES)
np.savez(sys.argv[2], **out)
print("wrote", sys.argv[2])
