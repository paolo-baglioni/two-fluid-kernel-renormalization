# Two-Fluid Kernel Renormalization

Code of *Two-Fluid Kernel Renormalization: Feature Learning as Condensation of Hidden Units in Bayesian
Networks* (Letter + Supplemental Material). Two independent programs, one per subdirectory, with the same
working scheme: every run is one command line, `main.py` creates a run folder named after the parameters,
saves `parameters.json` and the results there, and can be resubmitted after a walltime kill to continue
where it stopped. Both read the data from `../data` (torchvision layout, downloaded on first use) and
share `data.py`, so the theory and the sampler see exactly the same subsets, normalization and ±1 labels.

```
two-fluid-kernel-renormalization/
├── hmc-code/            HMC (NUTS) sampling of the Bayesian one-hidden-layer network   → ../hmc-runs/<name>/
├── th-code/             theory predictions: infinite width, KR and 2F-KR on the same data → ../th-runs/<name>/
├── deepbays/            the version of the deepbays package used by the code (installed from here)
├── figures/real-data/   scripts and analysed data that redraw Fig. 1, Fig. 2 and Fig. S1 (no run needed)
└── condensate-env.yml   the conda environment
```

Each subdirectory has its own `README.md` with the options, the output files and the run procedure.

## Installation (before running anything)

Clone the repository, create the conda environment and install the `deepbays` package of this repository into it:
```
git clone https://github.com/paolo-baglioni/two-fluid-kernel-renormalization.git
cd two-fluid-kernel-renormalization
conda env create -f condensate-env.yml       # Python 3.13, numpy, scipy, matplotlib, jax, numpyro, torch, torchvision, jupyter
conda activate condensate-env
pip install -e ./deepbays                    # the deepbays version shipped here, not the one on PyPI
```
This is enough on a laptop (CPU). For HMC on a GPU (the cluster), add the CUDA build of jax in the same
environment:
```
pip install "jax[cuda12]==0.10.1"
```
Every command below and in the subdirectories assumes `conda activate condensate-env`.

## `hmc-code/` — the simulations

Samples the posterior of the one-hidden-layer network (erf or relu, `N1` hidden units, temperature `T`,
Gaussian priors `l0`, `l1`) on a two-class task with NUTS (numpyro / jax, GPU), either on all the weights or,
with `--collapsed`, on the hidden weights only with the readouts integrated out. Every saved sample gives the
train loss, the test loss, the bulk renormalization `Qbulk` and the number of condensed units `nCond`.

- `main.py` — the run; `python main.py -h` lists the options.
- `data.py` — MNIST / Fashion-MNIST / CIFAR two-class tasks and the single-index teacher task.
- `observables.py` — readout posterior given the hidden weights (`v̄`, `Cov`): condensed units, `Qbulk`, exact
  conditional losses, collapsed likelihood.
- `BNNclass.py`, `functions.py` — network definition and helpers; the environment is `condensate-env.yml` at the top of the repository.
- `jobSetup.ipynb` — writes the SLURM scripts of `sbatch/` (GPU partition), one per run, plus `submit_all.bash`.
- `sbatch/` — the generated scripts, one per run (name = run name); `report/` — where SLURM writes the job reports.

**Condensed units** (SM Sec. S1, `observables.gap_condensed`). Given the hidden weights, the conditional readout
means `v̄_i` are computed exactly. In every sample the values `z_i = |v̄_i| √l1` are sorted in decreasing order and
the ratios `z_(j) / z_(j+1)` are computed for `j = 1 … kmax` (`--kmax`, default 20). If the largest of them is at
least `rstar` (`--rstar`, default 1.55), the `j` units above it are condensed, otherwise none is. 1.55 is about the
99.9% quantile of the largest ratio for a purely Gaussian bulk of 1000 units, whatever its width, so a Gaussian
bulk is flagged in ~0.15% of the samples. The criterion uses only the samples, with no reference to the prior
width. `Qbulk = l1 ⟨v̄_i² + Cov_ii⟩` is averaged over the other (bulk) units.

Output: `../hmc-runs/<name>/` with `trainLoss.npy`, `testLoss.npy`, `Qbulk.npy`, `nCond.npy`,
`readoutMean.npy` (with `--saveReadouts`: the `v̄_i √l1` of all units, for the sorted readouts of Fig. 1c),
`lastConfig.npz`, `checkpoint.pkl`, `parameters.json`, `output.txt`. Runs made with older versions also hold
`Q.npy`, `nCondensed.npy` (3σ cut), `Qgap.npy`, `nGap.npy` (3σ + gap) and `QgapMin.npy`, `nGapMin.npy`
(3σ + gap ≥ 1.55); these are no longer written. The options `--thr`, `--minGap`, `--saveCondensate` were removed.

Restarts: resubmitting the same command continues the chain from `checkpoint.pkl`. `--initFrom <run folder>`
starts a new chain from the last weights of another run (same network and task, typically a thermalized run at
the same or a smaller `P`), with a new warmup; the run name gets `_init_P_<P of that run>`. `--tag` sets the
prefix of the run name (default `hmc`): runs with the gap-only criterion are launched with `--tag hmcgap`, so
they never resume or overwrite the older `hmc-` folders.

## `th-code/` — the theory

Computes, for a list of couples `(N1, P)` on the same data, the predictions of infinite width (`iw`), kernel
renormalization (`kr`) and two-fluid kernel renormalization (`2fkr`): KR bulk plus `m` condensed units, with
the occupation `m*` chosen by the sector free energies `F(m)`. Each sector `m` is found by the Gaussian
closure (clipped curvature, SM Eq. S21) on the full eigendecomposition of the `P × P` NNGP kernel, recomputed at
every `P`. CPU only. Every 2F-KR observable that is saved (train and test loss, `Q`, readouts) is the one of the
sector `m*` alone: the sectors are not averaged.

The bulk readouts of the sector `m*` are Gaussian across units with `σ_v² = Q_m − 1/(1+M)` (SM Sec. S4,
`readouts-2fkr.npy`), which is what Fig. 1(c) compares with the HMC readouts.

- `main.py` — the run; `python main.py -h` lists the options.
- `theory_2FKR.py` — the theory, class `FC_1HL_2FKR` (deepbays interface: `preprocess` / `optimize` /
  `predict` / `averageLoss`, plus `readout_spectrum`).
- `kernels.py` — NNGP kernels (erf, relu) and activations with their derivatives.
- `data.py` — identical to `hmc-code/data.py`.
- `jobSetup.ipynb` — writes the SLURM scripts of `sbatch/` (CPU partition, one task per couple); `report/` — job reports.
- `tests/` — `test_components.py` (every formula against dense / Monte Carlo / grid references),
  `test_main.py` (command line, naming, output files, restart), `run_point.py` (one point, verbose),
  `paper_tables.py` (one point of Tables S1–S2 of the paper), `README-validation.md` (results against HMC
  and against the paper).

Output: `../th-runs/<name>/` with `trainLoss-{iw,kr,2fkr}.npy`, `testLoss-{iw,kr,2fkr}.npy`,
`testLossBand-2fkr.npy`, `orderParams-{kr,2fkr}.npy`, `readouts-2fkr.npy`, `sectors-2fkr.json`,
`points/`, `output.txt`.

## `figures/real-data/` — the figures

`fig1.py`, `fig2.py` and `figS1.py` redraw Fig. 1, Fig. 2 and Fig. S1 from the analysed HMC results and the theory
curves stored in the same folder, with no simulation and no theory run:
```
cd figures/real-data
python3 fig2.py              # writes fig2.pdf next to the script
```
`figures/real-data/README.md` describes the data files and how they were produced.

## Typical workflow

```
conda activate condensate-env
cd hmc-code && python main.py --task mnist --labels 4 9 --P 1000            # sample one network
cd ../th-code && python main.py --task mnist --labels 4 9 --N1 1000 --P 1000  # predict the same point
```
The run names of the two programs share the same stem (`<task><labels>_<act>_N0_.._N1_.._L_1_l0_.._l1_.._P_.._Pt_.._T_..`),
so a theory run and the HMC runs it predicts can be matched by name.
