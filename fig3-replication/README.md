# Replication of Figure 3 and Figure S2

Figure 3 of *Two-Fluid Kernel Renormalization: Feature Learning as Condensation of Hidden Units in Bayesian
Networks*: one-hidden-layer students on Gaussian inputs, N = N0, T = 0.05, λ0 = λ1 = 1.

There is one HMC code in the repository, `hmc-code/`.  This folder holds everything else that the replication needs.
The figures themselves, with the analysed results they read, are in `../figures/teacher/` (its `README.md` says how to
redraw them without running anything).  **All commands below are run from `fig3-replication/`.**

| path | content |
|---|---|
| `../hmc-code/` | the HMC sampler; its existing files are **not modified** |
| `../hmc-code/run.py`, `../hmc-code/teacher_data.py` | new files next to it: two-index teacher, kept configurations, safer run names (see `MODIFICATIONS.md`) |
| `theory/` | theory written from scratch (`replica.py`, `run_fig3.py`, `DERIVATION.md`), independent of `../th-code/` |
| `jobs/` | writes and submits the SLURM scripts for the Parma cluster |
| `analysis/` | `collect_hmc.py` turns the run folders into `../figures/teacher/hmc-results/summary.json`; `compare_hmc_theory.py` |
| `tests/` | checks of the theory and of the sampler |
| `requirements/`, `container/` | pinned dependencies (every package, with hashes) and an Apptainer recipe |
| `results/cluster/` | logs and job accounting of the runs on Parma |
| `../figures/teacher/` | `fig3.py`, `figS2.py`, `theory_table.py`, and the results they read (`hmc-results/`, `th-results/`) |

## Environments

Two independent environments, each fully pinned for Linux x86_64:

```bash
bash setup_env.sh theory
```

```bash
bash setup_env.sh hmc
```

or, as a single image, `apptainer build container/fig3.sif container/fig3.def`.  Inside the container the
repository root must be visible: `--bind "$(dirname "$PWD")"`, as in the job scripts.
Do not load a CUDA module for the HMC environment: the CUDA libraries are pinned wheels and only the driver of the
node is used. The `environment.yml` shipped with the sampler is not used: it lists macOS arm64 builds with a
CPU-only jaxlib and cannot recreate an environment on a Linux GPU node.

`requirements/hmc-cuda12.lock` needs a host with glibc 2.27 or newer.  The Parma nodes run CentOS 7 (glibc 2.17),
so there the container is the only route; its base image (`python:3.14.0-slim-bookworm`) is pinned by digest.  The CUDA
lock file was installed, with hash checking, when the image was built on Parma on 2026-12-10 (image sha256
`e5de57a4435b8b9f…`, 3.1 GB).  The CPU and theory lock files **have not yet been installed** on a Linux machine.  The theory results in `../figures/teacher/th-results/` were produced on
macOS (Apple M4 Pro) with the versions pinned in `requirements/theory.lock` (except matplotlib, 3.8.0 there).

## Theory

```bash
.venv-theory/bin/python tests/test_theory.py
```

```bash
.venv-theory/bin/python theory/run_fig3.py relu erf two0.5 two1
```

Single-index cases take seconds; the two-condensed-unit branches take tens of minutes on 8 cores.

### Results

| case | transition | this code, α | published, α |
|---|---|---|---|
| ReLU | no condensate → one unit | 2.057 | 2.05 |
| erf | no condensate → one unit | 3.502 | 3.50 |
| two-index, γ = 0.5 | no condensate → one unit | 3.932 | 3.9 |
| two-index, γ = 0.5 | one → two units | 10.150 | 10.1 |
| two-index, γ = 1 | no condensate → two units | 4.836 | 4.83 |

For γ = 1 the crossings 0 → 1 (4.843) and 1 → 2 (4.834) are between metastable branches.

The published theory curves, read from the vector paths of the figure with its own axis ticks, were compared with
these results at the loads where the published lines have vertices: test loss without condensate agrees within
0.02 % and with condensed units within 0.32 % (largest next to the low-load end of a branch); readout and cosine
in (e) within 0.002; Φ1 − Φ0 in (d) within 0.001.  The comparison was made after the theory code was written; the
script for it is not part of this repository.

**Spinodals are not determined.**  Lowest loads with a converged condensed solution: ReLU 1.906, erf 3.172,
γ = 0.5: 3.562 (one unit) and 9.000 (two), γ = 1: 4.344 (one) and 4.513 (two).  Just below each of them the
solver failed to converge without collapsing, so these are upper bounds.  The published condensed branches begin
at plotting-grid loads above them (2.0, 3.25, 4.0, 10.0, 4.5, 4.75), although the caption describes the dashed
lines as reaching the spinodal; panel (a) shows no dashed condensed segment.

## HMC on the Parma cluster

From `fig3-replication/`, on the cluster:

```bash
sbatch container/build_parma.slurm
```

When the image is built, run the sampler checks on a CPU node:

```bash
sbatch jobs/check_parma.slurm
```

When they report `ALL CHECKS PASSED`, queue a GPU test (checks on the GPU and a timing run) with the production
runs behind it:

```bash
bash jobs/submit_parma.bash
```

By default: 43 runs (the 40 points of the published figure, plus ReLU α = 0.5 at N0 = 250 and 500 and
γ = 0.5, α = 10 at N0 = 1000); 1000 warmup + 20000 sampling epochs (one epoch is one step of the sampler); one sample every 10; 10000 test points (the
sampler's default is 1000).  `jobs/make_jobs.py -h` lists the options (panels, chain seeds, data seed,
`--collapsed`, SLURM settings).  A job killed by the 24 h walltime continues when its script
(`jobs/sbatch/*.bash`) is submitted again with `sbatch`.  Measured on the L40S GPUs of Parma: 9–19 min per run for
N0 = 250 and 12–25 min for N0 = 500 (`results/cluster/job_accounting.txt`); the first 40 runs took about 3 h on up to 4 GPUs.  The three added runs: 22 min (N0 = 500) and 49 min
(N0 = 1000) on a GPU; ReLU N0 = 250, α = 0.5 ran on a CPU node (`--cpu`, 8 cores, 1 h 54 min) because the GPUs were busy.

On another cluster use `jobs/make_jobs.py` directly, with `--venv` (made by `setup_env.sh hmc`) or `--apptainer`.

The loads α = P/N0 and sizes in `make_jobs.py` were read off the published figure.

## Figure

On the cluster, collect the runs:

```bash
apptainer exec --bind "$(dirname "$PWD")" container/fig3.sif python3 analysis/collect_hmc.py
```

This writes `../figures/teacher/hmc-results/summary.json`.  Copy it back (or stay on a machine with the theory
environment) and draw Fig. 3 and Fig. S2:

```bash
cd ../figures/teacher
python3 fig3.py && python3 figS2.py        # needs numpy, scipy, matplotlib (e.g. .venv-theory/bin/python)
```

The theory curves are written by `theory/run_fig3.py` to `../figures/teacher/th-results/`:

```bash
.venv-theory/bin/python theory/run_fig3.py relu erf two0.5 two1
```

`collect_hmc.py` drops the warmup rows (the sampler stores them first in every history) and then half of the
sampling as burn-in.  Look at `halves` in its output and at the traces before trusting a point: near a transition a
chain started from the prior can sit in the metastable branch for a long time.

## Results of the HMC runs (2026-12-04 to 12-09, Parma)

The 43 default runs (one chain per point, `dataSeed` 1234, chain seed 0) completed: 2100 history rows each, all on the
GPU, none restarted; checks and the GPU test in `results/cluster/`.  Figure: `../figures/teacher/fig3.py`; every point against
the theory: `../figures/teacher/hmc_vs_theory.md` (`analysis/compare_hmc_theory.py`).

* The points lie on the theory branches.  erf (b), in the condensed phase: within 1.3 % of the one-unit loss
  (N0 = 250 and 500); two-index γ = 0.5 (c): one unit within 1.4 % (α = 5–8), two units within 0.5 % (α = 10–14);
  γ = 1 (f): two units within 0.3 % at α = 8, 10 and 2.5–4.6 % at α = 5–6, just above the transition.
* ReLU (a), condensed phase: 3–6 %, with the sign flipping between N0 = 250 (above the theory) and N0 = 500 (below).
  The statistical error of the chain is 0.1–0.3 %, so this is a finite-size or sample effect (one data set per size),
  not noise; it has not been separated from a systematic difference.
* ReLU at α = 0.5, no condensate (added 2026-12-09): N0 = 250 gives 0.5218 ± 0.0013 (theory 0.5198, +0.4 %);
  N0 = 500 gives 0.5337 ± 0.0005 (+2.7 %, far outside the chain's error).  The deviation does not shrink with N0, so it
  is not a finite-size effect; the likely cause is the single data set per size (P = 125, 250), not checked.  The
  kernel scale Q does approach the theory with size: 0.855 and 0.945 against 0.952.
* γ = 0.5, α = 10, N0 = 1000 (added 2026-12-09; the N0 = 250 chain jumps from one to two units): the chain is on one
  unit from the first saved row to the end (all 2100 rows; test loss 0.03498 ± 0.00002, theory one unit 0.03509,
  two units 0.0260).  One chain only: this agrees with a finite-size explanation but cannot show that the N0 = 250
  jump is a finite-size effect.
* Condensed unit of erf (e), α = 4–6: readout c within 0.01 and cosine with the teacher within 0.005 of the theory.
* Next to a transition the chains are between phases, as expected for N0 = 250–500: ReLU α = 2.0 and 2.1, erf
  α = 3.5, γ = 0.5 α = 4 (halves of the chain differ by 12 %, not equilibrated), γ = 1 α = 4–4.8 (about 1.8 units
  above the sampler's threshold although the theory has none).  γ = 1 is in the two-unit phase at α = 5.0 and not
  clearly at 4.8 (loss between the KR and one-unit values), consistent with the theory's 4.836.
* Not reproduced: the open symbols and diamonds of the published figure (seeded starts).
* These 43 runs were made with the sampler of commit `42ddf01` (same `hmc-code/` as `33ee5b7`) in a Python 3.12 image.
  The sampler of `38d6c5d` in the Python 3.14 image reproduces four of them (ReLU N0 = 250 α = 3, erf N0 = 500 α = 5,
  γ = 0.5 N0 = 250 α = 12, γ = 1 N0 = 250 α = 8): the 2100 rows of `trainLoss`, `testLoss` and `nCondensed` are
  identical to the last bit, `Q` differs by at most 3·10⁻⁶ (GPU, 2026-12-10).  Logs: `results/cluster/*py314.log`.

## What Figure 3 cannot be reproduced with this sampler

* **Seeded starts** (open symbols in a, b, c; diamonds in f): not run here.  The current
  sampler has `--initFrom` (start from the last weights of another run).
* **Two-index teacher** (c, f): not in the sampler; supplied here by `hmc-code/teacher_data.py` from the description
  y = erf(η1) + γ erf(η2), ΘᵀΘ = 1. The data therefore need not coincide with those behind the published points.
* **Panel (e)** needs readouts and weights per sample; the sampler keeps only the last configuration
  (`--keepConfigs` keeps one per checkpoint).

## Issues found in the sampler

1. The run name omits `dataSeed` (also `thr`, `savingStep`, `bufferSize`, `targetAccept`). Two runs that differ only
   in `dataSeed` get the same folder, and the second one "restarts" from the first's chain **on different data**,
   appending to its histories while `parameters.json` keeps the old seed. `run.py` adds `dataSeed` to the name.
2. The warmup samples are written as the first `warmup // savingStep` rows of every history; the READMEs do not say so.
3. `environment.yml` is not portable (above).
4. Without a visible GPU it runs on the CPU and only says so in its output.  The job scripts stop instead.

Checked and consistent: `observables.py` (Q, condensed count, exact losses, collapsed likelihood) against dense numpy
in both of its branches (`tests/test_sampler_formulas.py`); priors, scalings, noise variance and the single-index
data against the model (by reading).  On a Parma CPU node (`jobs/check_parma.slurm`, 2026-12-04): a run stopped and
restarted gives a trajectory identical to an uninterrupted one; test loss and Q of the last sample agree with an
independent numpy recomputation.  The same checks on a GPU are part of `jobs/gpu_test_parma.slurm`.
