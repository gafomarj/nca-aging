"""
Tests of *why* the evolved NCA ages (uses genome.npz, the Figure-4 organism; no retraining).

  Test 1  noise after development: xi = 0.125 during development (t < 35), then
          xi_post in {0, 0.03, 0.06, 0.1, 0.125, 0.2}.  Does the face hold without noise?
  Test 2  hidden decline: does an organ's internal "margin" (target-type logit minus the best
          other logit) erode BEFORE the organ visibly disappears?  Also: hidden-channel drift.
  Test 4  clamp the reference: after t = 35, (b) remove noise from the hidden channel only,
          (c) freeze the hidden channel at its t = 35 value, (d) remove noise from the
          type channels only (control).

Writes tests.png and prints the key numbers.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nca_aging as m

G = np.load("genome.npz")["G"]
N_RUNS, T = 50, m.T_LIFE
SEED = 123
ORG = list(m.ORGANS)
TMASK = {k: m.TARGET == k for k in range(m.NG)}


def run(xi_post=(m.XI,) * m.NC, freeze_hidden=False, record_margin=False, seed=SEED):
    """Lifetime run; xi_post = per-channel noise after development."""
    rng = np.random.default_rng(seed)
    nca = m.NCA(G[None]); nca.reset(batch=N_RUNS)
    xi_post = np.asarray(xi_post, np.float32)
    score = np.zeros((N_RUNS, T + 1))
    organ = np.zeros((N_RUNS, T + 1, 3))
    margin = np.zeros((N_RUNS, T + 1, 3)) if record_margin else None      # per organ
    cls_margin = np.zeros((T + 1, 3)) if record_margin else None         # per cell class
    hid_drift = np.zeros((N_RUNS, T + 1, 3)) if record_margin else None
    h35 = None
    for t in range(T + 1):
        if t > 0:
            xi = m.XI if t <= m.T_DEV else xi_post
            nca.step(rng, xi=xi)
            if freeze_hidden and t > m.T_DEV:
                nca.c[..., m.NG:] = h35
        if t == m.T_DEV:
            h35 = nca.c[..., m.NG:].copy()
        g = m.cell_types(nca.c)
        score[:, t] = m.pattern_score(g)
        for j, k in enumerate(ORG):
            organ[:, t, j] = (g[:, m.ORGANS[k]] == m.TARGET[m.ORGANS[k]]).mean(1)
        if record_margin:
            L = nca.c[..., :m.NG]
            tl = np.take_along_axis(L, np.broadcast_to(m.TARGET[None, ..., None], L.shape[:3] + (1,)), -1)[..., 0]
            other = np.where(np.eye(m.NG)[m.TARGET][None] > 0, -np.inf, L).max(-1)
            mg = tl - other
            for j, k in enumerate(ORG):
                margin[:, t, j] = mg[:, m.ORGANS[k]].mean(1)
                if h35 is not None:
                    hid_drift[:, t, j] = np.abs(nca.c[..., m.NG][:, m.ORGANS[k]] - h35[..., 0][:, m.ORGANS[k]]).mean(1)
            for k in range(m.NG):
                cls_margin[t, k] = mg[:, TMASK[k]].mean()
    return dict(score=score, organ=organ, margin=margin, cls_margin=cls_margin, hid=hid_drift)


def smooth25(x):
    """centred 25-step moving average with correct normalisation at the edges"""
    k = np.ones(25)
    return np.convolve(x, k, mode="same") / np.convolve(np.ones_like(x), k, mode="same")


def loss_time(organ_series):
    """time after development of the last moment the (smoothed) organ score was >= 0.5;
    None if the organ is still present at the end."""
    sm = smooth25(organ_series)
    if sm[-100:].mean() >= 0.5:
        return None
    ok = np.flatnonzero(sm[m.T_DEV:-100] >= 0.5)
    return None if len(ok) == 0 else m.T_DEV + ok.max()


def survival(organ):
    """fraction of all organs (runs x 3) still present at each time (smoothed >= 0.5)."""
    sm = np.apply_along_axis(smooth25, 1, organ)
    return (sm >= 0.5).mean(axis=(0, 2))


# ----------------------------------------------------------------------------- run everything
print("Test 1: noise after development")
XIS = [0.0, 0.03, 0.06, 0.1, 0.125, 0.2]
t1 = {xi: run(xi_post=(xi,) * m.NC) for xi in XIS}
for xi in XIS:
    s = survival(t1[xi]["organ"])
    print(f"  xi_post={xi:5.3f}: mean score t=1500 {t1[xi]['score'][:, -1].mean():6.1f}   "
          f"organs present t=500 {s[500]:.2f}  t=1500 {s[-1]:.2f}")

print("  median organ lifetime after development (Kaplan-Meier style, censored at 1500):")
for xi in XIS:
    org = t1[xi]["organ"]
    lt = [loss_time(org[i, :, j]) for i in range(N_RUNS) for j in range(3)]
    s = survival(org)
    med = np.flatnonzero(s < 0.5)
    med = (med[med > m.T_DEV][0] - m.T_DEV) if (med > m.T_DEV).any() else None
    print(f"    xi={xi:5.3f}: lost {sum(l is not None for l in lt):3d}/150, "
          f"median lifetime {'>1465' if med is None else med}"
          + ("" if xi == 0 or med is None else f",  1/xi^2 = {1/xi**2:7.1f}, ln(median) = {np.log(med):.2f}"))

print("Test 2: hidden decline (baseline noise)")
base = run(record_margin=True)
pre, post, surv = [], [], []
W = 400
for i in range(N_RUNS):
    for j in range(3):
        tl = loss_time(base["organ"][i, :, j])
        if tl is not None and tl - W >= m.T_DEV:
            pre.append(base["margin"][i, tl - W:tl + 51, j])
            post.append(base["hid"][i, tl - W:tl + 51, j])
        elif tl is None:
            surv.append((base["margin"][i, :, j], base["hid"][i, :, j]))
pre, post = np.array(pre), np.array(post)
print(f"  organ-loss events with {W} steps of history: {len(pre)}; organs never lost: {len(surv)}")
if len(pre):
    print(f"  margin of lost organs: {W} steps before loss {pre[:, 0].mean():.2f}, 200 before "
          f"{pre[:, W - 200].mean():.2f}, 50 before {pre[:, W - 50].mean():.2f}, at loss {pre[:, W].mean():.2f}")
if surv:
    sm = np.array([s[0] for s in surv])
    print(f"  margin of surviving organs: t=35 {sm[:, 35].mean():.2f}, t=500 {sm[:, 500].mean():.2f}, "
          f"t=1500 {sm[:, -1].mean():.2f}")
print("  mean margin by cell class (bg, face, organ) at t=35 / 500 / 1500:",
      [tuple(np.round(base['cls_margin'][t], 2)) for t in (35, 500, 1500)])

print("Test 4: clamp the reference (hidden channel) after development")
x = m.XI
t4 = {
    "baseline": base,
    "hidden channel noise-free": run(xi_post=(x, x, x, 0.0)),
    "hidden channel frozen at t=35": run(freeze_hidden=True),
    "type channels noise-free (control)": run(xi_post=(0.0, 0.0, 0.0, x)),
}
for k, r in t4.items():
    s = survival(r["organ"])
    print(f"  {k:36s} mean score t=1500 {r['score'][:, -1].mean():6.1f}   organs present t=1500 {s[-1]:.2f}")

np.savez("tests_data.npz", **{f"t1_xi{xi}": t1[xi]["score"] for xi in XIS},
         margin=base["margin"], hid=base["hid"], cls_margin=base["cls_margin"])

# ----------------------------------------------------------------------------- figure
def pair_mean(x, axis=-1, P=12):
    """trailing average over one period: the adult tissue sits on a period-12 limit cycle
    (cell states repeat every 12 steps with noise off), which otherwise shows up as thick bands"""
    x = np.moveaxis(np.asarray(x, float), axis, -1)
    c = np.cumsum(x, -1)
    y = x.copy()
    y[..., P - 1:] = (c[..., P - 1:] - np.concatenate([np.zeros(x.shape[:-1] + (1,)), c[..., :-P]], -1)) / P
    return np.moveaxis(y, -1, axis)


INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SEQ = ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]   # one-hue ramp, light->dark
CAT = ["#1f1f1f", "#257de0", "#008a17", "#f2a600"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK})
fig, axs = plt.subplots(2, 2, figsize=(11, 8))
tt = np.arange(T + 1)


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.axvline(m.T_DEV, color=INK2, lw=1, ls=":")


ax = axs[0, 0]
for xi, c in zip(XIS, SEQ):
    ax.plot(tt, survival(t1[xi]["organ"]), color=c, lw=2, label=f"ξ after dev. = {xi}")
ax.set_title("Test 1 · organs still present vs. noise after development", loc="left", fontsize=10)
ax.set_xlabel("NCA time step"); ax.set_ylabel("fraction of organs present (50 runs × 3)")
ax.set_ylim(0, 1.03)
ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.08)); style(ax)

ax = axs[0, 1]
if len(pre):
    rel = np.arange(-W, 51)
    pre = pair_mean(pre)
    ax.plot(rel, pre.mean(0), color="#ec4647", lw=2, label=f"organs that are lost (n={len(pre)}), aligned to loss")
    ax.fill_between(rel, np.percentile(pre, 25, 0), np.percentile(pre, 75, 0), color="#ec4647", alpha=0.15, lw=0)
if surv:
    sm = np.array([s[0] for s in surv])
    ax.axhline(sm[:, m.T_DEV:].mean(), color="#257de0", lw=2, ls="--",
               label=f"organs never lost (n={len(surv)}), mean after t=35")
ax.axhline(0, color=INK2, lw=1)
ax.axvline(0, color=INK2, lw=1, ls=":")
ax.set_title("Test 2 · organ margin before the organ disappears (12-step avg.)", loc="left", fontsize=10)
ax.set_xlabel("steps relative to organ loss"); ax.set_ylabel("margin: target logit − best other\n(mean over organ cells; <0 = wrong type)")
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.grid(axis="y", color=GRID, lw=0.8)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)

ax = axs[1, 0]
names = ["background", "face", "organ"]
for k, c in zip(range(3), ["#6b6b6b", "#f2a600", "#ec4647"]):
    ax.plot(tt, pair_mean(base["cls_margin"][:, k]), color=c, lw=2, label=names[k] + " cells")
ax.axhline(0, color=INK2, lw=1)
ax.set_title("Test 2 · mean margin by cell class (all runs; 12-step avg.)", loc="left", fontsize=10)
ax.set_xlabel("NCA time step"); ax.set_ylabel("margin (target logit − best other)")
ax.legend(frameon=False, fontsize=8); style(ax)

ax = axs[1, 1]
for (k, r), c in zip(t4.items(), CAT):
    ax.plot(tt, survival(r["organ"]), color=c, lw=2, label=k)
ax.set_title("Test 4 · organs present when the hidden channel is protected", loc="left", fontsize=10)
ax.set_xlabel("NCA time step"); ax.set_ylabel("fraction of organs present")
ax.set_ylim(0, 1.03); ax.legend(frameon=False, fontsize=8, loc="lower left"); style(ax)

fig.suptitle("Why does the evolved NCA age?  (Figure-4 organism, 50 runs each, no retraining)", fontsize=11)
fig.tight_layout()
fig.savefig("tests.png", dpi=150)
print("wrote tests.png")
