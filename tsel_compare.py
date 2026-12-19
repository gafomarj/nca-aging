"""16x16 head-start controls: scored at step 35 (paper) vs at a random step in 30-40.  python3 tsel_compare.py"""
import numpy as np
import paper_extra as pe
import paper_stats as ps

pe.eval5([f"genome_pre_tsel_s{s}.npz" for s in range(30, 40)])
rng = np.random.default_rng(0)
print(f"{'arm':28s} {'solved':>6s} {'retention all [95% CI]':>26s} {'retention solved':>16s} {'organs@1500 solved':>18s}")
res = {}
for lab, tag in (("scored at step 35", "_pre"), ("scored at random step 30-40", "_pre_tsel")):
    R = pe.row(tag, range(30, 40)); res[lab] = R
    ret = np.array([r["retention"] for r in R]); lo, hi = ps.boot_ci(ret, rng)
    sol = [r for r in R if r["dev"] >= ps.SOLVED]
    print(f"{lab:28s} {len(sol):>3d}/{len(R):<3d} {ret.mean():8.3f} [{lo:.3f}, {hi:.3f}]     "
          f"{np.mean([r['retention'] for r in sol]):10.3f} {np.mean([r['organs'] for r in sol]):16.2f}")
a = [r["retention"] for r in res["scored at step 35"]]; b = [r["retention"] for r in res["scored at random step 30-40"]]
print("permutation p (all genomes):", round(ps.perm_p(np.array(b), np.array(a), rng), 4))
