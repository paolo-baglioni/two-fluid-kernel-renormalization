# Figures on real data

Scripts and data that reproduce the three figures with real data of *Two-Fluid Kernel Renormalization*:
Fig. 1 and Fig. 2 of the manuscript and Fig. S1 of the Supplemental Material. Everything the scripts read is in
this folder, so no simulation and no theory run is needed.

```
figures/real-data/
├── fig1.py                     Fig. 1: two-fluid picture (sketch, bulk Q, sorted readouts)
├── fig2.py                     Fig. 2: test loss on five tasks
├── figS1.py                    Fig. S1: train loss and bulk Q on the same five tasks
├── mplstyle_parma_deepfc.py    matplotlib style (font sizes, column width), imported by the three scripts
├── pdf/                        reference copies of the three figures, as written by the scripts
├── hmc-results/                HMC averages and errors, already analysed
└── th-results/<task>/          theory curves: infinite width (NNGP), KR and 2F-KR
```

## How to run

The scripts need `numpy`, `scipy` and `matplotlib`, which are all in the `condensate-env` environment of this
repository (see the `README.md` at the top level for the installation):
```
conda activate condensate-env
cd figures/real-data
python3 fig1.py                   # writes fig1.pdf in this folder
python3 fig2.py                   # writes fig2.pdf
python3 figS1.py                  # writes figS1.pdf
```
Each script takes a few seconds and prints the path of the PDF it saved. The paths are relative to the
script, so the scripts can be started from any directory.

The scripts use the non-interactive `Agg` backend of matplotlib and open no window. With the versions of
`condensate-env` (matplotlib 3.10.6 and its bundled fonts) the output does not depend on the screen or on the
interactive backend of the machine, so two runs give the same figure pixel for pixel. This was checked on
macOS. The folder `pdf/` holds the output of the three scripts, to compare with your own run.

Fig. 2 and Fig. S1 of the paper are the output of `fig2.py` and `figS1.py`. Panels (b) and (c) of Fig. 1 are
the output of `fig1.py`. The sketch of panel (a) was redrawn by hand for the paper, so the published Fig. 1
differs from the output of `fig1.py` in that panel and in the page layout.

## What each figure shows

All the networks have one hidden layer with `N1 = 1000` units, temperature `T = 0.05` and Gaussian priors
`l0 = l1 = 1`. The load is `alpha = P / N1` and the test set has `Pt = 1000` examples.

| script | task | panels |
|---|---|---|
| `fig1.py` | MNIST 4 vs 9, erf | (a) sketch. (b) bulk renormalization `Q` against `alpha`: KR, 2F-KR and HMC, with the number of condensed units `m*` of 2F-KR. (c) sorted readouts at `alpha = 6`: HMC, KR bulk, 2F-KR bulk and 2F-KR condensed units. |
| `fig2.py` | Fashion-MNIST 1 vs 9 and 5 vs 9 (erf), MNIST 0 vs 1 and 4 vs 9 (ReLU), CIFAR-10 0 vs 1 (ReLU) | test loss against `alpha`: NNGP, KR, 2F-KR and HMC, with `m*` under each 2F-KR point. |
| `figS1.py` | same five tasks | first row: train loss. Second row: bulk `Q` (KR, 2F-KR, HMC). |

Two choices are made in the scripts and not in the data:
- `fig1.py`, panel (b), plots `P = 250, 500, 1000, 2000, 6000, 11000` (list `P_b` at the top of the script).
- `fig2.py` and `figS1.py` do not plot `P = 1500`.

## Data

Every array is stored as `.npy`, with one column per value of `P`. The `.txt` files in `hmc-results/` hold the
same numbers in plain text, one line per `P`.

### `hmc-results/`

- `hmc-<act>-<task>-<labels>.npy` (for example `hmc-relu-mnist-49.npy`): rows
  `[alpha, P, train loss, error, test loss, error, bulk Q, error]`. These are averages over the thermalized
  part of the chains, with errors from blocking, as described in Sec. S1 of the Supplemental Material.
  `Q` is measured on the units that are not condensed.
- `readout-spectrum-mnist49-erf-P6000.npy`: rows `[rank, median, 10th percentile, 90th percentile]` of the
  sorted readout means `|vbar_i| sqrt(l1)`, rank by rank, over the 9600 samples of the last two thirds of the
  chain at `P = 6000`. Panel (c) of Fig. 1 plots the median. This file is a reduction of the saved samples of
  the run (`readoutMean.npy`, 14400 samples of the 1000 readouts), which are too large for the repository.

| file | values of `P` |
|---|---|
| `hmc-erf-mnist-49` | 250, 500, 1000, 2000, 3000, 4000, 6000, 11000 |
| `hmc-erf-fashion-19`, `hmc-erf-fashion-59`, `hmc-relu-mnist-01`, `hmc-relu-mnist-49` | 250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 11000 |
| `hmc-relu-cifar-01` | 250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000 |

### `th-results/<task>/`

One folder per task (`mnist49_erf`, `fashion19_erf`, `fashion59_erf`, `mnist01_relu`, `mnist49_relu`,
`cifar01_relu`), copied without changes from the run folders written by `th-code/main.py` (arrays rebuilt
with `--collect` by the version of `th-code` in this repository). The theory points
are at `P = 250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 11000` (`10000` for CIFAR-10).

- `trainLoss-iw.npy`, `testLoss-iw.npy`: infinite width (NNGP). Rows `[P, loss, bias, variance, N1, P]`.
- `trainLoss-kr.npy`, `testLoss-kr.npy`: KR, same rows.
- `trainLoss-2fkr.npy`, `testLoss-2fkr.npy`: 2F-KR, same rows. The losses are those of the sector `m*` alone
  (the sectors are not averaged), like `Q` and the readouts.
- `orderParams-kr.npy`: rows `[P, Q_KR, N1, P]`.
- `orderParams-2fkr.npy`: rows `[P, Q_KR, Q_2FKR, m*, N1, P, F(m*), number of sectors]`.
- `readouts-2fkr.npy`: standard deviation of the bulk readouts in units of the prior standard deviation.
  Row 1 is KR and row 2 is 2F-KR (row 0 is `P`). Used in panel (c) of Fig. 1.
- `sectors-2fkr.json`: for every `P`, every sector `m` that was evaluated, with `F(m)`, `Q_m`, the losses and
  the condensed readouts. Panel (c) of Fig. 1 takes the condensed readouts of the sector `m*` from here.
  The entry `pi` holds the weights `e^F(m)` normalized over the sectors. It is a diagnostic and enters no
  observable.
- `parameters.json`: the parameters of the run and the command line that produced it.

The full description of these files is in `th-code/README.md`.

## Where the data come from

- The theory curves are the output of `th-code/main.py`. The command of each run is saved in the
  `"command"` field of its `parameters.json`.
- The HMC numbers are averages of the observables saved by `hmc-code/main.py`, one run for each task and
  each `P`.

Rerunning the theory and the simulations is described in the `README.md` of `th-code/` and `hmc-code/`.
