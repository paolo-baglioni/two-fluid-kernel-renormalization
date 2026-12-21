# Modifications with respect to Paolo's code

Reference: `hmc-code/` of `paolo-baglioni/2fkr-debug`, branch `main`, commit `5c3a54f`.

## One HMC code, existing files not modified

The replication runs `hmc-code/` itself; there is no second copy.  No existing file of `hmc-code/` is changed.  Two
files are added there, `run.py` and `teacher_data.py`.  To check it:

```bash
git diff 5c3a54f --stat -- hmc-code th-code deepbays
```

lists the two new files and nothing else.  `th-code/` and `deepbays/` are neither used nor touched.  The theory in
`fig3-replication/theory/` was written from scratch.

## Added around the sampler (`hmc-code/run.py`)

`run.py` imports `main.py` and replaces some of its functions at run time.  What it changes:

| addition | why |
|---|---|
| `--task two_index --gamma G` (data from `teacher_data.py`) | Fig. 3 (c, f) uses y = erf(η1) + γ erf(η2), ΘᵀΘ = 1, which the sampler does not provide |
| `--keepConfigs`: copies every checkpointed `lastConfig.npz` into `<run>/configs/` | the sampler overwrites it, and the cosine with the teacher needs more than one configuration |
| `gamma` and a non-default `dataSeed` added to the run name and to `parameters.json` | the sampler's run name omits `dataSeed`: two runs that differ only in the data would share a folder, and the second would continue the first one's chain on different data |

Model, priors, likelihood, NUTS call, warmup and observables are the sampler's.  `teacher_data.py` draws the first
teacher direction and the inputs in the order of `data.py`, so weights (1, 0) give its single-index data
bit for bit.

## Options of the sampler set to non-default values (`jobs/make_jobs.py`)

| option | here | sampler default |
|---|---|---|
| `--epochs` (warmup included) | 21000 | 5·10^7 (until the walltime) |
| `--Pt` | 10000 | 1000 |
| `--bufferSize` | 20 | 100 |
| `--keepConfigs` | on | off |

`--warmup 1000`, `--savingStep 10`, `T = 0.05`, `λ0 = λ1 = 1` and `dataSeed 1234` are the defaults or those of the
figure.

## Environment

The sampler's `environment.yml` lists macOS arm64 builds with a CPU-only jaxlib, so it cannot be installed on a
Linux GPU node.  Instead, `requirements/*.lock` (every package pinned, with hashes) and `container/fig3.def`
(base image pinned by digest) are used, with the versions of `environment.yml`: Python 3.14.0, jax and jaxlib
0.7.2, numpyro 0.19.0, numpy 2.3.4, scipy 1.16.3, npy-append-array 0.9.19.  One difference: `ml-dtypes` is 0.5.3
instead of 0.5.1, which has no Python 3.14 wheel on PyPI.  The CUDA 12 libraries are added as wheels.

## Added in `fig3-replication/`

| directory | content |
|---|---|
| `jobs/` | writes and submits one SLURM script per run (Parma) |
| `analysis/` | collects the runs (`collect_hmc.py`) and compares them with the theory (`compare_hmc_theory.py`) |
| `tests/` | checks of the sampler (restart, recomputation of observables) and of the theory |
| `theory/` | independent theory code |

Outside this folder: `figures/teacher/` (scripts that draw Fig. 3 and Fig. S2, with the analysed HMC results and the
theory results they read), organised like `figures/real-data/`.
