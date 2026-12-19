"""Lives of 8x8 blank-egg organisms: noise kept vs noise off after step 40; snapshots.
   python3 g8life.py <genome.npz> <out.npz>"""
import os, sys, numpy as np
T_OFF = int(os.environ.get("LIFE_OFF", 40))   # noise switched off after this step in the "off" lives
from map_territory import set_env
d = np.load(sys.argv[1]); set_env(d)
import nca_aging as m
TIMES = [0, 1, 2, 3, 5, 10, 20, 40, 100, 150, 300, 1500]
res = {}
for mode in ("on", "off"):
    n = m.NCA(d["G"][None]); n.reset(batch=50); rng = np.random.default_rng(1)
    org, cor, snaps = [], [], {}
    for t in range(0, 1501):
        if t > 0:
            n.step(rng, xi=m.XI if (mode == "on" or t <= T_OFF) else 0.0)
        g = m.cell_types(n.c)
        if t % 5 == 0:
            org.append(((g == 2) & (m.TARGET == 2)).sum((1, 2)) / (m.TARGET == 2).sum()); cor.append((g == m.TARGET).mean((1, 2)))
        if t in TIMES:
            snaps[t] = g.copy()
    res[f"org_{mode}"], res[f"cor_{mode}"] = np.array(org), np.array(cor)
    for t in TIMES:
        res[f"g{t}_{mode}"] = snaps[t]
np.savez(sys.argv[2], times=np.arange(0, 1501, 5), snap_times=np.array(TIMES), **res)
