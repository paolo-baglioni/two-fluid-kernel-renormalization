# Reproducing the data-averaged results (Fig. 3 and Fig. S2)

Gaussian inputs with a single-index or two-index teacher, `N1 = N0`, `T = 0.05`, `l0 = l1 = 1`, load `alpha = P / N0`. The
test loss of the HMC runs is compared with the replica theory of the sectors with 0, 1 and 2 condensed units.

The material is in three folders; the code of `hmc-code/`, `th-code/` and `deepbays/` is **not** modified or
reused for the theory.

| folder | content |
|---|---|
| `figures/data-averaged/` | `fig3.py`, `figS2.py`, the analysed HMC results (`hmc-results/`) and the theory results (`th-results/`) |
| `th-data-averaged/` | the theory, written from scratch: `replica.py`, `run_fig3.py`, `DERIVATION.md`, tests |
| `hmc-data-averaged/` | the HMC runs: entry point `run.py` around `hmc-code/main.py`, SLURM jobs for the Parma cluster, container, pinned requirements, sampler tests, logs |

## 1. Redraw the figures (a few seconds, no run needed)

```
conda activate condensate-env              # numpy, scipy, matplotlib, numba; installation in README.md
cd figures/data-averaged
python3 fig3.py                            # fig3.pdf   (Fig. 3 of the Letter, one column)
python3 figS2.py                           # figS2.pdf  (Fig. S2 of the Supplemental Material)
```

The details, and what every data file contains, are in `figures/data-averaged/README.md`.

## 2. Recompute the theory (minutes; tens of minutes for two condensed units)

```
cd th-data-averaged
python test_theory.py                      # checks of the formulas
python run_fig3.py relu erf two0.5 two1    # writes ../figures/data-averaged/th-results/<case>.json
```

Needs numpy, scipy and numba (all in `condensate-env`). The derivation is in `th-data-averaged/DERIVATION.md`, the results in `th-data-averaged/README.md`.

## 3. Rerun the HMC simulations (Parma cluster, GPU)

The runs are not made on a laptop. `hmc-data-averaged/README.md` gives the whole procedure; in short, from `hmc-data-averaged/`:

```
bash setup_env.sh hmc                      # or: sbatch container/build_parma.slurm  (Apptainer image, Python 3.14)
bash jobs/submit_parma.bash                # 43 runs: writes and submits one SLURM script per point
```

The runs write `hmc-data-averaged/hmc-runs/<name>/`. The sampler is `hmc-code/main.py`, started through
`hmc-data-averaged/run.py`, which adds the two-index teacher, keeps configurations and extends the run name; it does not
change `main.py` (`hmc-data-averaged/MODIFICATIONS.md`). Every chain starts from the sampler's default initialisation, no
run is seeded or planted.

## 4. From the runs to the figures

```
cd hmc-data-averaged
python3 analysis/collect_hmc.py            # run folders -> ../figures/data-averaged/hmc-results/summary.json
python3 analysis/compare_hmc_theory.py     # every point against the theory -> ../figures/data-averaged/hmc_vs_theory.md
cd ../figures/data-averaged && python3 fig3.py && python3 figS2.py
```

`collect_hmc.py` drops the warmup rows and the first half of the sampling and takes errors from blocks; look at `halves`
and at the histories before trusting a point near a transition.
