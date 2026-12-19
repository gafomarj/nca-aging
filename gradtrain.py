"""Can this network represent the exact 16x16 face?  Train the same cell rule by gradient descent.

Same model as nca_aging.py (blank egg, directional sensing, S=8, R=16, noise 0.125, state clip +-3,
action clip +-1, zero-state wall). Loss: class-balanced cross-entropy of the three type numbers
against the target, averaged over steps T0..T1 of a noisy rollout. The trained weights are packed
into an ordinary genome and checked with the numpy model, so the evaluation is identical to the
evolved organisms'.

  python3 gradtrain.py <seed> <out.npz> [dir=1]
"""
import os, sys, time, numpy as np
seed, out = int(sys.argv[1]), sys.argv[2]
DIR = (sys.argv[3] if len(sys.argv) > 3 else "1") == "1"
os.environ.update(NCA_GRID="16", NCA_BLANK="1", NCA_TSEL="40,150", NCA_TIES="wrong", NCA_BAL="1",
                  NCA_DIR="1" if DIR else "0", NCA_S="8", NCA_R="16", NCA_NH=os.environ.get("GT_NH", "1"))
import torch
import nca_aging as m
torch.manual_seed(seed); torch.set_num_threads(1)
NY, NX, NC, NG, S, R = m.NY, m.NX, m.NC, m.NG, m.S, m.R
T = torch.tensor(m.TARGET, dtype=torch.long)
cls_w = torch.tensor([1.0 / (m.TARGET == k).sum() for k in range(NG)], dtype=torch.float32)
cls_w = cls_w / cls_w.sum() * NG

P = {k: torch.nn.Parameter(0.1 * torch.randn(*shp)) for k, shp in m.SHAPES.items() if k != "c0"}
if os.environ.get("GT_INIT"):            # start from an evolved genome's weights
    U = m.unpack(np.load(os.environ["GT_INIT"])["G"][None].astype(np.float32))
    P = {k: torch.nn.Parameter(torch.tensor(U[k][0])) for k in P}
LR = float(os.environ.get("GT_LR", 1e-3))
opt = torch.optim.Adam(P.values(), lr=LR)
ITERS, B = int(os.environ.get("GT_ITERS", 3000)), 8
T0, T1 = [int(v) for v in os.environ.get("GT_WIN", "40,100").split(",")]
SCALE = float(os.environ.get("GT_SCALE", 1.0))
ST_ACT = os.environ.get("GT_STACT", "1") == "1"


def rollout(steps, B, xi=m.XI):
    c = torch.zeros(B, NY, NX, NC); r = torch.zeros(B, NY, NX, R); hist = []
    wall = torch.tanh(P["bs"])
    for t in range(steps):
        E = torch.tanh(c @ P["Ws"] + P["bs"])
        Ep = wall.expand(B, NY + 2, NX + 2, S).clone()
        Ep[:, 1:-1, 1:-1] = E
        views = [Ep[:, dy:dy + NY, dx:dx + NX] for dy in range(3) for dx in range(3)]
        s = torch.cat(views, -1) if DIR else sum(views) / 9.0
        r = torch.tanh(s @ P["Wr"] + r @ P["Ur"] + P["br"])
        ar = r @ P["Wo"] + P["bo"]
        a = ar + (torch.clamp(ar, -m.A_LIM, m.A_LIM) - ar).detach() if ST_ACT else torch.clamp(ar, -m.A_LIM, m.A_LIM)
        u = c + a + xi * torch.randn_like(c)
        c = u + (torch.clamp(u, -m.C_LIM, m.C_LIM) - u).detach()   # forward: the model's clip; backward: pass-through,
                                                                   # so saturated (tied) type numbers still get a gradient
        hist.append(c)
    return hist


t0 = time.time()
for it in range(ITERS):
    hist = rollout(T1, B)
    logits = torch.stack(hist[T0 - 1:T1], 0)[..., :NG]             # (steps, B, NY, NX, 3)
    loss = torch.nn.functional.cross_entropy(SCALE * logits.reshape(-1, NG), T.expand(logits.shape[:-1]).reshape(-1), weight=cls_w)
    opt.zero_grad(); loss.backward()
    for p in P.values():                                            # per-tensor gradient normalisation
        p.grad /= p.grad.norm() + 1e-8
    opt.step()
    for g in opt.param_groups: g["lr"] = LR * (0.1 ** (it / ITERS))     # smooth decay to LR/10
    if it % 100 == 0 or it == ITERS - 1:
        with torch.no_grad():
            g = hist[-1][..., :NG]; top = g.topk(2, -1).values
            acc = ((g.argmax(-1) == T) & (top[..., 0] - top[..., 1] >= 1e-3)).float().mean().item()
        print(f"iter {it:5d}  loss {loss.item():.4f}  correct at step {T1}: {acc:.3f}  [{time.time()-t0:.0f}s]", flush=True)

G = np.concatenate([np.zeros(m.SIZES["c0"])] + [P[k].detach().numpy().ravel() for k in m.SHAPES if k != "c0"]).astype(np.float64)
np.savez(out, G=G, seed=seed, S=S, R=R, balanced=True, ref="none", mem_eps=0.02, mem_xi=0.0, regen=False, grid=16, t8="one",
         quiet=False, soft=False, tsel=np.array([40, 150]), t_dev=35, fade0=15, fade1=25, blank=True, r_t=1.0, stag="all",
         ties="wrong", dir=DIR, nh=m.NH, start_p=np.nan, trained_by="gradient")
# check with the numpy model
sc, org, _ = m.lifetime(G, n_runs=30, T=1500)
corr = (sc / m.N_CELLS + 1) / 2
f = m.fitness(G[None], np.random.default_rng(0), n_rep=50)[0]
print(f"numpy check: correct@40 {corr[:, 40].mean():.3f} @100 {corr[:, 100].mean():.3f} @150 {corr[:, 150].mean():.3f} "
      f"@1500 {corr[:, 1500].mean():.3f}  perfect@100 {(corr[:, 100] == 1).mean():.2f}  fitness {f:.1f}")
