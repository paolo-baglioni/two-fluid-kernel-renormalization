# hmc-code — HMC of the one-hidden-layer network, one command per run

Restructured copy of the sampler of `~/hmc-nn-debug` (NUTS via numpyro / jax, step size and mass matrix
adapted in the warmup; single precision by default, `--float64` for double). All parameters are given on
the command line; `main.py` creates the run folder `../hmc-runs/<name>/` with `parameters.json` and appends
the observables to it while sampling. It only prints to stdout: the sbatch scripts redirect it to
`<folder>/output.txt`. Every saved sample gives the train loss, the test loss and
the bulk renormalization `Q` and the number of condensed units (gap criterion, SM Sec. S1). Analysis elsewhere.

## Files
- `main.py` — the run (`python main.py -h` lists the options).
- `jobSetup.ipynb` — writes the SLURM scripts `sbatch/<name>.bash` for a list of command lines; each script
  just runs `python3 main.py <options>`.
- `data.py` — MNIST / Fashion-MNIST / CIFAR two-class tasks (same subset and normalization as deepbays, labels ±1;
  Fashion-MNIST classes: 0 T-shirt/top, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal, 6 Shirt, 7 Sneaker, 8 Bag, 9 Ankle boot),
  single-index teacher `y = g(w*·x/√N0)` with Gaussian inputs (`--task single_index --teacherAct erf|relu`).
  The data live in `../data` (default `--dataDir`, torchvision layout: `MNIST/`, `FashionMNIST/`,
  `cifar-10-batches-py/`); torchvision downloads a missing dataset there on first use.
- `observables.py` — readout posterior given `W` (`v̄`, `Cov`) → `Q`, condensed units; collapsed likelihood.
- `BNNclass.py`, `functions.py` — unchanged from `hmc-nn-debug`. The environment is `../condensate-env.yml`
  (installation: `../README.md`); `environment.yml` here is the older `for-numpyro` export, no longer used.

## Run
```
conda activate condensate-env
python main.py --task mnist --labels 4 9 --P 1000                 # erf, N1 = 1000, T = 0.05, l0 = l1 = 1
python main.py --task mnist --labels 0 1 --P 4000 --act relu
python main.py --task mnist --labels 4 9 --P 4000 --saveReadouts   # readout spectrum (Fig. 1c)
python main.py --task fashion --labels 0 6 --P 1000                # Fashion-MNIST T-shirt/top vs Shirt
python main.py --task single_index --N0 40 --N1 500 --P 2000      # Fig. 2(e): erf teacher, Gaussian inputs
python main.py --task mnist --labels 0 1 --P 1000 --act relu --s 16        # Fig. 3: l1 = s, T = 0.05/s
python main.py --task cifar --labels 0 1 --N0 3072 --P 1000 --act relu --s 1000
python main.py --task mnist --labels 4 9 --P 4000 --collapsed     # readouts integrated analytically (SM)
python main.py --task mnist --labels 0 1 --P 1000 --act relu --s 1000 --float64   # double precision (slower on GPU)
python main.py --task mnist --labels 4 9 --P 11000 --act relu --warmup 2000 \
    --initFrom ../hmc-runs/hmc-mnist49_relu_N0_784_N1_1000_L_1_l0_1.0_l1_1.0_P_6000_Pt_1000_wp_1000_T_0.05   # start from a P=6000 run
```
Chain length: `--epochs` trajectories in total, of which `--warmup` are warmup (defaults 5e7 and 1000:
sampling then goes on until the walltime stops the job), one sample saved every `--savingStep` trajectories,
outputs flushed every `--bufferSize` saved samples.

## Output of a run (`../hmc-runs/<name>/`, one value per saved sample)
- `parameters.json` — the parameters (including the command line); `output.txt` — the log, written by the
  `>` redirection of the sbatch script (locally: `python main.py ... > ../hmc-runs/<name>/output.txt`).
- `trainLoss.npy`, `testLoss.npy` — MSE of the sampled network (`--collapsed`: of the exact conditional predictor).
- `Qbulk.npy` — `Q = l1 ⟨v̄_i² + Cov_ii⟩` over the bulk (non-condensed) units. Condensed units, per sample (SM Sec. S1,
  `observables.gap_condensed`): sort `z_i = |v̄_i| √l1` in decreasing order and compute the ratios `z_(j) / z_(j+1)` for
  `j = 1 … --kmax` (default 20). If the largest is `≥ --rstar` (default 1.55) the `j` units above it are condensed,
  otherwise none. 1.55 is about the 99.9% quantile of the largest ratio for a purely Gaussian bulk of 1000 units,
  independent of its scale: a Gaussian bulk is flagged in ~0.15% of the samples.
- `nCond.npy` — number of condensed units.
- Older runs also hold `Q.npy`, `nCondensed.npy` (3σ cut), `Qgap.npy`, `nGap.npy` (3σ + gap) and `QgapMin.npy`,
  `nGapMin.npy` (3σ + gap ≥ 1.55), written by earlier versions; they are no longer updated.
- `readoutMean.npy` — `(samples, N1)` float32, the conditional readout means `v̄_i √l1` of every unit (prior standard
  deviations, unsorted), only with `--saveReadouts`: the sorted readout spectrum of Fig. 1(c). 4·N1 bytes per sample
  (40 MB for 10 000 samples at N1 = 1000).
- `lastConfig.npz` — the last saved weights (`w1`, `w_out`).
- `checkpoint.pkl` — the full sampler state after the last stint (weights, momentum, step size, mass matrix,
  stint counter), rewritten atomically after every stint.

## Starting procedure (automatic, printed at the top of the output)
- Folder already holds the train / test histories and `checkpoint.pkl` → **restart**: the last configuration and
  the sampler state are loaded, the chain continues and appends to the same files (the trajectories are the
  same an uninterrupted run would have produced; rows written after the last checkpoint by a job killed
  mid-stint are dropped first). A larger `--epochs` extends a finished run; `parameters.json` records every restart.
  An output that did not exist when the run started (e.g. `Qbulk.npy`, `nCond.npy` for runs started before they were
  added, or `readoutMean.npy` when `--saveReadouts` is added on a restart) begins at the restart: its rows are the
  **last** samples of the chain (align them to the end of `trainLoss.npy`).
- Otherwise → **start from scratch**. `--fresh` forces this even if a checkpoint exists.
  The initial weights are numpyro's default (every weight uniform in (−2, 2)), or, with `--initFrom <run folder>`,
  the `lastConfig.npz` of another run with the same network and sampler (N0, N1, L, `--collapsed`; task, labels and
  activation are checked against its `parameters.json`), typically the same task at a smaller P. At large P the
  chains started from the default can stay stuck: the warmup adapts the mass matrix before the chain reaches the
  posterior (inverse mass ~1e-5, train loss far above the smaller-P runs; seen at P = 11000 MNIST 4 vs 9 relu even
  with `--warmup 3000`). From the weights of a smaller-P run the warmup starts close to the posterior. The run name
  gets `_init_P_<P of that run>`, so it never resumes the folder of a default-started run. `--initFrom` is ignored
  on a restart (the chain continues from its own checkpoint).

So after the walltime kills a job, just submit the same sbatch file again.
