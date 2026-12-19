# Where the goal is stored decides whether it ages

Code, evolved genomes and paper for *"Where the goal is stored decides whether it ages: evidence from evolved
cellular automata"* (Zack Dulberg, MD, PhD, 2026). The paper is in [`paper/main.pdf`](paper/main.pdf), with its LaTeX
source in `paper/main.tex`.

The work starts from the neural-cellular-automaton model of aging of Pio-Lopez, Hartl & Levin (2025,
*Adv. Sci.* 12:e09872, doi:10.1002/advs.202509872). It asks where an evolved organism stores its target pattern
once it has been reached, and how that affects aging.

## Requirements

Python 3 with NumPy and Matplotlib. `gradtrain.py` also needs PyTorch. Everything runs on a CPU.

## The model: `nca_aging.py`

This file holds the cellular automaton, the scoring rule, the evolution strategy (separable CMA-ES) and the
lifetime runs. Settings are chosen with environment variables. Each genome file stores the settings it was
evolved with, and `map_territory.set_env(np.load(genome))` restores them before analysis.

| Variable | Meaning | Default |
|---|---|---|
| `NCA_GRID` | grid size: 16 = face, 8 = test bed | 16 |
| `NCA_INIT=prepattern` | start evolution from a rough face egg (the "head start") | off |
| `NCA_BLANK=1` | blank egg: all cells start at zero, only the network evolves | 0 |
| `NCA_REF=memory`, `NCA_MEM_EPS`, `NCA_MEM_XI` | slow per-cell memory, its rate and its noise | none, 0.02, 0 |
| `NCA_TSEL=a,b` | score each trial run at a random step between a and b | fixed step 35 |
| `NCA_TAVG=1` | with `NCA_TSEL`, average the score over steps a..b | 0 |
| `NCA_BAL=1` | balanced score (each cell type counted equally) | 0 |
| `NCA_IOU=1` | overlap score (mean intersection-over-union of the cell types) | 0 |
| `NCA_TIES=wrong` | a cell whose two largest type numbers are tied counts as wrong | first |
| `NCA_DIR=1` | directional sensing: neighbour inputs side by side instead of averaged | 0 |
| `NCA_S`, `NCA_R`, `NCA_NH` | sensor size, controller size, number of signal numbers per cell | 8, 8, 1 |
| `NCA_INIT_GENOME`, `NCA_SIGMA` | start evolution from an evolved genome, with this step size | none, 0.3 |
| `NCA_TAG` | suffix for the output file `genome{TAG}_s{seed}.npz` | "" |

Train with `python3 nca_aging.py train <seed> <generations>`. Examples for the main organisms in the paper:

```sh
# Head-start face organism (Sections 3.1-3.2); about 10 min
NCA_INIT=prepattern NCA_TAG=_pre python3 nca_aging.py train 32 1500
# Same with a per-cell memory (Section 3.3)
NCA_INIT=prepattern NCA_REF=memory NCA_TAG=_mem0.02 python3 nca_aging.py train 30 1500
# Test bed, blank egg, ties counted as wrong (Section 3.4)
NCA_GRID=8 NCA_BLANK=1 NCA_TSEL=40,150 NCA_TIES=wrong NCA_TAG=_g8tie python3 nca_aging.py train 62 2000
# Full face from a blank egg (Section 3.5), stage 1 then stage 2; several hours each
NCA_BLANK=1 NCA_TSEL=40,150 NCA_TIES=wrong NCA_BAL=1 NCA_DIR=1 NCA_R=16 NCA_TAG=_f16w_dir3k \
  python3 nca_aging.py train 85 3000
NCA_BLANK=1 NCA_TSEL=40,150 NCA_TAVG=1 NCA_TIES=wrong NCA_IOU=1 NCA_DIR=1 NCA_R=16 \
  NCA_INIT_GENOME=genome_f16w_dir3k_s85.npz NCA_SIGMA=0.1 NCA_TAG=_f16w_stage \
  python3 nca_aging.py train 85 1500
```

## Evolved genomes

The `genome*.npz` files are the evolved organisms analysed in the paper. Key ones:

| File | Organism |
|---|---|
| `genome_pre_s3*.npz` | head-start face organisms (controls) |
| `genome_mem0.02_s3*.npz` | head-start face organisms with memory |
| `genome_g8repro_s68.npz` | test-bed blank-egg organism s68 |
| `genome_g8tie_s6*.npz`, `genome_g8tie_s7*.npz` | test-bed blank-egg organisms, ties counted as wrong |
| `genome_f16w_dir3k_s8*.npz` | face from a blank egg, stage 1 (bars) |
| `genome_f16w_stage_s85.npz` | face from a blank egg, stage 2: the best face organism |

## Analysis scripts

| Script | Produces |
|---|---|
| `figure4.py` | reproduction of Figure 4 of Pio-Lopez et al. |
| `paper_figs.py`, `paper_stats.py`, `paper_snaps.py`, `paper_extra.py` | main figures and statistics for the face organisms |
| `map_territory.py`, `map_territory_all.py` | push tests and resting-pattern drift |
| `flips.py`, `flips_fig.py` | 20,000-step lives |
| `tradeoff.py`, `regen.py` | regrowth and memory-noise trade-off |
| `s68.py`, `s68_fig.py`, `tie_fig.py` | dissection of blank-egg organisms (damage, noise, grid size) |
| `devsize*.py`, `face_fig.py` | face-from-a-blank-egg experiments |
| `g8repro.py`, `g8life.py`, `g8blank*.py` | scoring-window experiments |
| `gradtrain.py` | PyTorch re-implementation and gradient-training test |
| `nca_h24.py`, `h24_analysis.py`, `flag_fig.py` | faithful re-implementation of Hartl et al. (2024) |

`NOTES.md` is the running lab notebook from the project. It is less polished than the paper, and some of its
early conclusions were later revised.

## License

MIT; see `LICENSE`.
