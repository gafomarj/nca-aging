# Minimal reproduction: Pio-Lopez, Hartl & Levin (2025), "Aging as a Loss of Goal-Directedness", Adv. Sci. 12:e09872

- `nca_aging.py` — NCA model (Eqs. 1–3), fitness (Eq. 5), sep-CMA-ES, lifetime runs.
- `figure4.py` — runs the evolved NCA 50× for 1500 steps and draws `figure4.png`.
- `genome.npz` — the evolved genome used for the figure (= `genome_pre_s32.npz`).

```
NCA_INIT=prepattern NCA_TAG=_pre python3 nca_aging.py train 32 1500   # ~10 min, CPU, numpy only
python3 figure4.py genome_pre_s32.npz                                  # ~10 s
```

## Matches the paper
16×16 grid, 4 channels (3 cell-type + 1 hidden), cell type = argmax, Moore neighbourhood with
fixed boundary, per-neighbour sensor embedding averaged then a recurrent controller, action clip
[-1,1], state clip [-3,3], update noise ξ=0.125, t_D = 35, t_A = 1500, 50 runs, Eq. 5 fitness,
genome = initial cell states + network weights, CMA-ES family optimiser.

## Our choices / deviations (paper defers these details to Hartl et al. 2024)
- Network size: sensor 8, recurrent controller 8 (plain tanh RNN in place of the paper's "RGRN").
- Eq. 5 weights r_T = 1, r_S = 0.5 (values not stated in the paper).
- Separable (diagonal) CMA-ES, popsize 64, 1500 generations.
- **Search initialisation.** Starting from random genomes (seeds 0–3, 3000 generations), evolution
  always got stuck on "face + background correct, no eyes/mouth" (score 224/256). We therefore
  started the search with the initial-state genes set to a rough prepattern of the face
  (`NCA_INIT=prepattern`). Evolution still has to make the cells build and hold the pattern
  against noise, and selection still only scores the first 35 steps. At t=0 about 85% of the
  cells already have the right type (see figure, column t=0), so "development" here is
  mostly error-correction of a noisy prepattern rather than growth from scratch.
  2 of 4 prepattern seeds reached a perfect 256 by t≈20; seed 32 is used.
- Figure y-axis is the per-step pattern term 2·n_correct − N (no cumulative bonus/penalty terms),
  smoothed with a 15-step moving average.

## Extension: corrupted-start training (p = 0.2) — not in the paper
Each training rollout starts from the clean face prepattern with 20% of cells replaced by random
states U(-1,1)^4, drawn fresh each time; only the network weights evolve (4 rollouts/score).
```
NCA_START_P=0.2 NCA_NREP=4 NCA_TAG=_p0.2 python3 nca_aging.py train 41 1500
python3 figure4.py genome_p0.2_s41.npz figure4_p0.2_s41.png      # each run gets its own corrupted start
```
Result (4 seeds, 40–43): none reached a perfect face at t=35 (best ≈ 240/256).
- s42, s43: wipe out organs (face + background only, the same trap as before).
- s40: times the face to look right exactly at t=35 and not otherwise (score ≈ 20 at t=20 and t=100).
- s41 (best): partly repairs organs, then organ tissue overgrows the face; ages much faster
  (mean score ≈ −60 at t=1500 vs ≈ 200 for the original genome).

## Mechanism tests (`python3 tests.py` → `tests.png`, ~1 min; Figure-4 genome, no retraining)
1. Noise after development: with ξ = 0 after t = 35 the face holds for 1500 steps (organs 100%
   present); the adult tissue sits on a period-12 limit cycle with fixed cell types. Median organ
   lifetime scales ≈ 1/ξ² (T·ξ² ≈ 5–6 for ξ = 0.06–0.2), not exponentially in 1/ξ².
   Other genomes: seed 33 also holds with ξ = 0; seed 30 (imperfect solution) loses its organs
   deterministically within ~150 steps even with ξ = 0.
2. Organ cells' margin (target logit − best other) erodes steadily, ~1.7 → 0 over the 400 steps
   before an organ visibly disappears, then collapses within ~20 steps. Face/background margins stay ~3–4.
4. Removing noise from, or freezing, the hidden channel after t = 35 changes nothing; removing
   noise from the three type channels stops aging completely.

## Test 5: protected reference input (`NCA_REF=prepattern|position`, `python3 test5.py all` → `test5.png`)
Each cell's controller also receives a noise-free, never-updated input: its own initial state c0
("prepattern") or its (x, y) position. Same protocol as the controls (prepattern head start,
selection only at t = 35, 1500 generations, seeds 30–33).
- Stored prepattern: 4/4 seeds solve development; organs and face stay perfect (score 256) for
  1500 steps at ξ = 0.125 and 0.2; switching the reference off at t = 35 destroys organs in 4–8 steps;
  an erased eye regrows in 3/4 genomes (100% of runs). Organ states saturate at the ±3 clip.
- Position: only 1/4 seeds solve development, and that genome ignores the input (ablation has no
  effect) and ages like the controls, so this arm is inconclusive.
- Controls: an erased eye never regrows (0%).

## Test 6: slow self-written memory (`NCA_REF=memory NCA_MEM_EPS=ε`, `python3 test6.py` → `test6.png`)
Each cell reads mem ← mem + ε·(state − mem) (noise-free, starts at the cell's starting state, only it reads it).
- Arm A (same egg, ε = 0.005/0.02/0.1, seeds 30–31): all 6 solve development; organs 100% present
  for 1500 steps at ξ = 0.125 and 0.2, for every ε. Cell-type channels are 100% pinned at the ±3 clip:
  the memory acts as a per-cell identity lock. State-only damage is repaired (erased eye regrows 100%);
  damage that also overwrites the memory persists (erased eye 0% regrowth; ectopic organ patch stays in 2/3 genomes).
- Arm B (fresh corrupted face p = 0.1 each run, ε = 0.02 vs no memory, seeds 40–41): with memory both
  genomes form and keep organs (score ≈ 210 and 249 at t=1500, 12-step avg.); without memory one never
  forms organs (≈ 183) and the other declines steadily (≈ 247 → 112).

## Trade-off: noisy memory (`NCA_MEM_XI`, `python3 tradeoff.py` → `tradeoff.png`)
Memory noise ξm added (a) at test time to the 8 memory genomes and (b) during evolution (ε = 0.02,
ξm = 0.03/0.1/0.3, seeds 30–31). Damage = state AND memory overwritten at t = 200.
- No genome is both stable and able to regrow an erased eye: eye regrowth is 0 wherever the tissue is
  stable; it only appears (near chance) once the pattern is already breaking down.
- Removing an ectopic organ patch is possible while stable in 2 genomes (ε=0.02 s30; trained ξm=0.3 s30).
- Training with memory noise raises the noise the pattern tolerates (trained ξm=0.3: stable up to test ξm=0.3).

## Regeneration training (`NCA_REGEN=1`, `python3 regen.py` → `regen.png`)
Half of the training rollouts have one random organ erased (state + memory + recurrent memory) at
t ∈ [10, 20]; scored at t = 35. Arms: no memory, memory ε=0.02, memory ε=0.02 + ξm=0.3; seeds 30–31.
Result: evolution found no regeneration in 1500 generations. No genome regrows an erased organ,
whether erased during development (t = 12–35) or later (t = 50–1000). Training fitness (≈258–263)
equals what non-regenerating genomes score under the same damage protocol. Inconclusive about the
trade-off itself: a search failure, not evidence that stable + regenerating tissue is impossible.

## Main comparison for the paper (`python3 paper_stats.py` → `paper_main.png`, `paper_table.txt`)
10 genomes per arm (seeds 30–39), prepattern head start, selection at t ≤ 35, 1500 generations; each genome
run 50× for 1500 steps at ξ = 0.125. Retention = score(1400–1500) / score(35–100), over all genomes;
bootstrap 95% CI across genomes; permutation test against the control with the same state bound.
New controls: `NCA_QUIET=1` (an extra noise-free hidden channel in the state, sensed by neighbours) and
`NCA_SOFT=1` (leak c ← (2/3)c + a + noise instead of the absorbing ±3 clip).
- control: retention 0.50 [0.21, 0.77]; 6/10 solve development; the solved ones age most (final 0.21).
- quiet channel: 0.63 [0.43, 0.80], p = 0.50 vs control → a noise-free channel alone does not protect.
- noisy memory (ξm = 0.125, as noisy as the state): 0.996, p < 0.001; 10/10 solved → protection is not
  about the record being noise-free.
- memory: 0.995; prepattern reference: 1.000; both 10/10 solved, p < 0.001.
- soft bound: memory 10/10 solved and perfect for 1500 steps (so the result does not need the absorbing
  clip); the soft control never solves development (stuck at face without organs, ≈224), so its
  retention (0.99) is not comparable.

## Mechanism across genomes and the remaining items (`python3 noreturn.py`, `jointdrift.py`, `goalreach.py`, `paper_extra.py`)
- Neutral drift (all 6 control genomes that form organs): an eroded organ margin is left exactly where noise put
  it when noise is switched off (slope 1.00, change ≈ 0 after 12 and 100 steps). Organ lifetime × ξ² ≈ 6–10 at
  both ξ = 0.125 and 0.2 (random walk, not barrier escape); no aging at ξ = 0. The point of no return coincides
  with the visible loss (same 10-step window).
- Joint shift of state AND memory (`jointdrift.png`): controls keep a 0.5–3 shift (0% undone); memory genomes
  undo 100% up to δ = 3, fail at δ ≥ 4. The evolved response to the memory is a switch (state jumps −3 → +3 at a
  threshold; ≈ −1.75 in mem s32, ≈ −4.25 in noisy-memory s30).
- Correction vs. age (`goalreach.png`): a 0.5 nudge to organ values is kept (≈ 0.9–1.0) by controls at every age,
  including mid-development; memory genomes undo it at every age. With the head start, controls never steer
  toward the goal in this direction, so "correction fades after the goal is reached" cannot be tested here.
- Trade-off at n = 10 (`paper_tradeoff.png`): 0/10 genomes in either memory arm are both stable and regrow an
  erased eye (state + memory) at any test memory noise.
- Graded protection (`paper_graded.png`, ξm during evolution and life, 5 seeds): retention 1.00, 1.00, 0.96,
  0.84, 0.66 for ξm = 0, 0.125, 0.25, 0.5, 1 (organs at 1500: 1.00, 1.00, 0.74, 0.47, 0.28); at ξm = 2 only 1/5
  solve development. Aging returns gradually as the goal record gets noisier.
- Still unsolved: the soft-bound control (3000 generations: 1/10 solve) and both no-head-start arms (0/5 solve;
  stuck at face without organs).
