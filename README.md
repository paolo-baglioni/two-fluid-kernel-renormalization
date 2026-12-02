# 2fkr-debug

Code of *Two-Fluid Kernel Renormalization: Feature Learning as Condensation of Hidden Units in Bayesian
Networks* (Letter + Supplemental Material). Two independent programs, one per subdirectory, with the same
working scheme: every run is one command line, `main.py` creates a run folder named after the parameters,
saves `parameters.json` and the results there, and can be resubmitted after a walltime kill to continue
where it stopped. Both read the data from `../data` (torchvision layout, downloaded on first use) and
share `data.py`, so the theory and the sampler see exactly the same subsets, normalization and ±1 labels.

```
2fkr-debug/
├── hmc-code/   HMC (NUTS) sampling of the Bayesian one-hidden-layer network   → ../hmc-runs/<name>/
└── th-code/    theory predictions: infinite width, KR and 2F-KR on the same data → ../th-runs/<name>/
```

Each subdirectory has its own `README.md` with the options, the output files and the run procedure.

## `hmc-code/` — the simulations

Samples the posterior of the one-hidden-layer network (erf or relu, `N1` hidden units, temperature `T`,
Gaussian priors `l0`, `l1`) on a two-class task with NUTS (numpyro / jax, GPU). Every saved sample gives the
train loss, the test loss and the bulk renormalization `Q`; optionally the number of condensed units.

- `main.py` — the run; `python main.py -h` lists the options.
- `data.py` — MNIST / Fashion-MNIST / CIFAR two-class tasks and the single-index teacher task.
- `observables.py` — readout posterior given the hidden weights: `Q`, condensed units, collapsed likelihood.
- `BNNclass.py`, `functions.py` — network definition and helpers; `environment.yml` — the conda env (`for-numpyro`).
- `jobSetup.ipynb` — writes the SLURM scripts of `sbatch/` (GPU partition), one per run, plus `submit_all.bash`.
- `sbatch/` — the generated scripts, one per run (name = run name); `report/` — where SLURM writes the job reports.

Output: `../hmc-runs/<name>/` with `trainLoss.npy`, `testLoss.npy`, `Q.npy`, `nCondensed.npy`,
`lastConfig.npz`, `checkpoint.pkl`, `output.txt`.

## `th-code/` — the theory

Computes, for a list of couples `(N1, P)` on the same data, the predictions of infinite width (`iw`), kernel
renormalization (`kr`) and two-fluid kernel renormalization (`2fkr`): KR bulk plus `m` condensed units, with
the occupation `m*` chosen by the sector free energies `F(m)`. CPU only.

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

## Typical workflow

```
conda activate for-numpyro
cd hmc-code && python main.py --task mnist --labels 4 9 --P 1000            # sample one network
cd ../th-code && python main.py --task mnist --labels 4 9 --N1 1000 --P 1000  # predict the same point
```
The run names of the two programs share the same stem (`<task><labels>_<act>_N0_.._N1_.._L_1_l0_.._l1_.._P_.._Pt_.._T_..`),
so a theory run and the HMC runs it predicts can be matched by name.
