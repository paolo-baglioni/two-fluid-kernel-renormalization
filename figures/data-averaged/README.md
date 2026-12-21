# Figures on the teacher tasks

Scripts and data that reproduce the two figures with Gaussian inputs and a teacher of *Two-Fluid Kernel
Renormalization*: Fig. 3 of the Letter and Fig. S2 of the Supplemental Material. Everything the scripts read is in
this folder, so no simulation and no theory run is needed.

```
figures/data-averaged/
├── fig3.py                 Fig. 3: test loss for the ReLU teacher and the two-index teacher, gamma = 0.5 (one column)
├── figS2.py                Fig. S2: erf teacher, two-index teacher with gamma = 1, and the HMC histories
├── theory_table.py         the values of the theory (transitions, spinodal bounds, order parameters) -> theory_table.md
├── teacher_common.py       reading the results, drawing branches / points / histories; imported by the scripts
├── mplstyle_teacher.py     matplotlib style (fonts, colours, markers), imported by teacher_common.py
├── hmc-results/            HMC averages, errors and histories, already analysed
└── th-results/             theory: every branch of the four cases
```

## How to run

The scripts need `numpy`, `scipy` and `matplotlib`, which are all in the `condensate-env` environment of this
repository (see the `README.md` at the top level for the installation):
```
conda activate condensate-env
cd figures/data-averaged
python3 fig3.py                   # writes fig3.pdf in this folder
python3 figS2.py                  # writes figS2.pdf
python3 theory_table.py           # writes theory_table.md
```
Each script takes a few seconds and prints the path of the file it saved. The paths are relative to the script, so
the scripts can be started from any directory. `--png` also writes a PNG of the figures.

## What each figure shows

One hidden layer with `N1 = N0` units, temperature `T = 0.05`, Gaussian priors `l0 = l1 = 1`, Gaussian inputs and a
noiseless teacher. The load is `alpha = P / N0`. HMC: `N0 = 250` (black dots) and `N0 = 500` (open squares), one
chain per point, 1000 warmup and 20000 sampling epochs, one sample every 10 epochs, test set of 10000 examples. The
lines are the replica theory for no condensed unit (KR, green), one (orange) and two condensed units (blue): solid
where the sector has the largest free entropy, dashed where another one has a larger free entropy; vertical dotted
lines are the transitions.

| script | task | panels |
|---|---|---|
| `fig3.py` | ReLU teacher and student; two-index teacher `y = erf(eta_1) + gamma erf(eta_2)`, `gamma = 0.5`, erf student | (a), (b): test loss against `alpha`, theory and HMC. |
| `figS2.py` | erf teacher and student; two-index teacher with `gamma = 1` | (a), (b): test loss against `alpha`. (c): panel (b) of Fig. 3 cut at `alpha = 11`, with the two runs of (d) circled. (d): HMC histories of the test loss of the two circled runs (`N0 = 250`, `alpha = 4` and `10`), with the theory level of the sectors involved. |

Choices made in the scripts and not in the data:
- `fig3.py`, panel (a), does not plot `alpha = 2` (ReLU): its markers hide the circled point of `alpha = 2.1` in
  the narrow column. The point is in `hmc-results/summary.json` and in `hmc_vs_theory.md`.
- A marker is the mean of the test loss over the last half of the sampling epochs, with an error from 10 blocks.
  The histories of `figS2.py` are means over consecutive blocks of 100 epochs (200 blocks), warmup excluded.

## Data

### `hmc-results/summary.json`

A list with one entry per run (43 runs), written by `hmc-data-averaged/analysis/collect_hmc.py`: `task`
(`single_index` or `two_index`), `act`, `gamma`, `N0`, `N1`, `P`, `alpha`, `T`, `seed`, `dataSeed`, test and train loss
(`testLoss`, `testLoss_err`, ...), `Q` and `nCondensed` of the sampler, `halves` (the two halves of the averaged
part), `trace` (the history: 200 block means of the test loss), `trajectories` (sampling epochs), `units` (readout
and cosine with the teacher of the largest readouts, not used by the two figures).

### `th-results/<case>.json`

One file for each of `relu`, `erf`, `two0.5` (`gamma = 0.5`), `two1` (`gamma = 1`), written by
`th-data-averaged/run_fig3.py`:
- `points`: one entry per sector `m` (`label` `m0`, `m1`, `m2`) and load `alpha`: free entropy `Phi`, `testLoss`, the
  order parameters of the saddle point (`state`: `Q`, `c`, `b0`, `M`, `V`, `S`), the condensed units (`units`:
  readout `c` and cosines with the teacher directions), and whether the fixed point converged (`converged`,
  `iterations`, `error`; tolerance 1e-9).
- `transitions`: loads where the free entropies of two sectors cross (`m0->m1`, `m1->m2`, ...), and for
  `spinodal_m1`, `spinodal_m2` the pair of loads (converged, not converged) that brackets the lowest load at which
  the condensed solution was found: an upper bound of the spinodal, not a measurement of it.
- `notes`: how the file was made.

## Where the data come from

- The theory is the output of `th-data-averaged/run_fig3.py` (theory written from scratch, independent of
  `th-code/`; `th-data-averaged/DERIVATION.md` derives it):
  `python run_fig3.py relu erf two0.5 two1` writes the four files here.
- The HMC numbers are averages of the histories saved by `hmc-code/main.py`, started through `hmc-data-averaged/run.py`
  (which adds the two-index teacher to the sampler without modifying it) by the SLURM scripts that
  `hmc-data-averaged/jobs/make_jobs.py` writes. `hmc-data-averaged/analysis/collect_hmc.py` turns the run folders into
  `summary.json`. The 43 runs were made on the Parma cluster.

How to rerun everything is in `README-data-averaged.md` at the root of the repository.
