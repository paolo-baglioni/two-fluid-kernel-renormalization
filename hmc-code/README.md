# hmc-code: Hamiltonian Monte Carlo of the one-hidden-layer Bayesian network

Samples the posterior of the network

```
f(x) = N1^(-1/2) Σ_i v_i σ(w_i · x / √N0),     w_i ~ N(0, 1/λ0),   v_i ~ N(0, 1/λ1),
```

with a Gaussian likelihood of variance `T`, using the No-U-Turn Sampler (NUTS) of NumPyro on JAX. The step size
and the mass matrix are adapted during the warmup. One command is one run: all the parameters are given on the
command line, `main.py` creates the run folder `../hmc-runs/<name>/`, writes `parameters.json` there and appends
the observables while it samples.

Every saved sample gives the train loss, the test loss, the bulk renormalization `Q_bulk` and the number of
condensed units, as defined in Sec. S1 of the Supplemental Material.

## Files
- `main.py`: the run. `python main.py -h` lists the options.
- `BNNclass.py`: the network as a NumPyro model, its forward pass and the mean squared error of a set of samples.
- `observables.py`: the posterior of the readouts given the hidden weights, the condensed units, `Q_bulk`, the
  exact conditional losses and the likelihood with the readouts integrated out.
- `data.py`: the datasets (see "Data").
- `functions.py`: selection of the JAX device (GPU if available, otherwise CPU).

The environment is `../condensate-env.yml`. Its installation is described in `../README.md`.

## Run
```
conda activate condensate-env
python main.py --task mnist --labels 4 9 --P 1000                  # erf, N1 = 1000, T = 0.05, λ0 = λ1 = 1
python main.py --task mnist --labels 0 1 --P 4000 --act relu
python main.py --task fashion --labels 1 9 --P 2000                 # Fashion-MNIST Trouser vs Ankle boot
python main.py --task cifar --labels 0 1 --N0 3072 --P 1000 --act relu
python main.py --task mnist --labels 4 9 --P 6000 --saveReadouts    # also save the readouts of every unit
python main.py --task mnist --labels 4 9 --P 4000 --collapsed       # readouts integrated analytically
python main.py --task mnist --labels 4 9 --P 11000 --act relu --warmup 2000 \
    --initFrom ../hmc-runs/hmc-mnist49_relu_N0_784_N1_1000_L_1_l0_1.0_l1_1.0_P_6000_Pt_1000_wp_1000_T_0.05
```
The program prints to the standard output only. To keep the log, redirect it:
`python main.py ... > ../hmc-runs/<name>/output.txt`.

### Options

| group | option | default | meaning |
|---|---|---|---|
| network | `--N0` | 784 | input dimension (784 MNIST and Fashion-MNIST, 3072 or 1024 CIFAR-10) |
| | `--N1` | 1000 | hidden units |
| | `--L` | 1 | hidden layers |
| | `--l0`, `--l1` | 1, 1 | prior precisions `λ0` (hidden weights) and `λ1` (readouts) |
| | `--T` | 0.05 | temperature (variance of the likelihood) |
| | `--act` | `erf` | activation: `erf`, `relu`, `tanh`, `linear` |
| | `--s` | none | sets `λ1 = s` and `T = T / s` |
| data | `--task` | `mnist` | `mnist`, `fashion`, `cifar`, `single_index`, `linear`, `synthetic_1hl` |
| | `--labels` | 4 9 | the two classes (smaller label → −1, larger → +1) |
| | `--P` | required | training examples |
| | `--Pt` | 1000 | test examples |
| | `--dataSeed` | 1234 | seed of the data subset, or of the teacher |
| | `--teacherAct` | `--act` | nonlinearity of the `single_index` teacher |
| | `--dataDir` | `../data` | folder of the datasets |
| sampler | `--collapsed` | off | sample the hidden weights only, with the readouts integrated analytically |
| | `--targetAccept` | 0.8 | target acceptance probability of the step-size adaptation |
| | `--epochs` | 5·10⁷ | total number of trajectories, warmup included |
| | `--warmup` | 1000 | warmup trajectories |
| | `--savingStep` | 10 | one sample is saved every `savingStep` trajectories |
| | `--bufferSize` | 100 | saved samples per stint (the outputs are written after every stint) |
| | `--seed` | 0 | seed of the chain |
| | `--initFrom` | none | run folder whose last configuration is the initial one (see "Starting procedure") |
| | `--float64` | off | double precision (the default is single precision) |
| | `--progress` | off | NumPyro progress bar |
| observables | `--rstar` | 1.55 | threshold of the gap criterion |
| | `--kmax` | 20 | number of ratios among which the gap is searched |
| | `--saveReadouts` | off | also save the conditional readout means of all the units |
| run folder | `--runsDir` | `../hmc-runs` | where the run folders are created |
| | `--tag` | `hmc` | prefix of the run name |
| | `--fresh` | off | ignore a checkpoint found in the folder and start from scratch |

### Name of a run
```
<tag>-<task><labels>_<act>_N0_<N0>_N1_<N1>_L_<L>_l0_<λ0>_l1_<λ1>_P_<P>_Pt_<Pt>_wp_<warmup>_T_<T>
```
for example `hmc-mnist49_erf_N0_784_N1_1000_L_1_l0_1.0_l1_1.0_P_1000_Pt_1000_wp_1000_T_0.05`. A suffix is added
for every option that is not the default: `_teacher_<act>`, `_s_<s>`, `_collapsed`, `_float64`, `_seed_<seed>`,
`_init_P_<P>` (with `--initFrom`, the `P` of the run it starts from).

## Data
- **`mnist`, `fashion`, `cifar`**: two classes of MNIST, Fashion-MNIST or CIFAR-10. The images of the two classes
  are taken in the order of the dataset and permuted with `numpy.random.RandomState(dataSeed)`. The first `P`
  are the training set, and the first `Pt` of the test split (same procedure) are the test set. The inputs are
  normalized with the global mean and standard deviation of the training subset. Labels are ±1.
  For CIFAR-10, `--N0 3072` keeps the three colour channels and `--N0 1024` converts to grey levels.
  Fashion-MNIST classes: 0 T-shirt/top, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal, 6 Shirt, 7 Sneaker,
  8 Bag, 9 Ankle boot.
- **`single_index`**: Gaussian inputs and a teacher `y = g(w* · x / √N0)` with `|w*|² = N0`, where `g` is
  `--teacherAct` (`erf`, `tanh`, `linear`, or `relu` with its mean `1/√(2π)` subtracted).
- **`linear`**: `single_index` with `g` the identity.
- **`synthetic_1hl`**: a random one-hidden-layer teacher, from the `deepbays` package of this repository.

The datasets are read from `--dataDir` in the torchvision layout (`MNIST/`, `FashionMNIST/`,
`cifar-10-batches-py/`). A dataset that is missing is downloaded there by torchvision at the first use.
`data.py` is the same file as in `../th-code`, so the theory is computed on the same examples.

## Chain
The run consists of `--warmup` trajectories of warmup followed by stints of `savingStep × bufferSize`
trajectories. One sample is saved every `savingStep` trajectories, so each stint adds `bufferSize` rows to every
output. The number of stints is `(epochs − warmup) // (savingStep × bufferSize)`. With the default `--epochs`
the run goes on until it is stopped.

The samples of the warmup are saved too: the first `warmup / savingStep` rows of every output (100 with the
defaults) belong to the warmup and are not samples of the posterior.

## Output of a run
All the files are in `../hmc-runs/<name>/`. The `.npy` files have one row per saved sample.

- `parameters.json`: the parameters and the command line.
- `trainLoss.npy`, `testLoss.npy`: mean squared error of the sampled network on the training and on the test
  set. With `--collapsed` the readouts are not sampled, and the files hold the exact conditional losses
  `E_v[(f − y)² | W]`.
- `Qbulk.npy`: the bulk renormalization, `Q_bulk = λ1 ⟨v̄_i² + Var(v_i)⟩` averaged over the units that are not
  condensed.
- `nCond.npy`: the number of condensed units.
- `readoutMean.npy` (only with `--saveReadouts`): array `(samples, N1)` in single precision, with the conditional
  readout means `v̄_i √λ1` of all the units, in units of the prior standard deviation and in the order of the
  units. It takes `4 N1` bytes per saved sample.
- `lastConfig.npz`: the last saved weights (`w1`, and `w_out` unless `--collapsed`).
- `checkpoint.pkl`: the state of the sampler after the last stint (weights, step size, mass matrix, number of
  the stint). It is rewritten after every stint.

### Readouts and condensed units
Given the hidden weights `W`, the readouts are Gaussian under the posterior. With `Φ_μi = σ(w_i · x_μ / √N0) / √N1`,

```
Cov = (λ1 1 + ΦᵀΦ / T)⁻¹,        v̄ = Cov Φᵀ y / T,
```

and `Var(v_i) = Cov_ii`. These are computed for every saved sample. The condensed units are found with the gap
criterion:

1. sort `z_i = |v̄_i| √λ1` in decreasing order;
2. compute the ratios `z_(j) / z_(j+1)` for `j = 1 … kmax`;
3. if the largest ratio is at least `rstar`, the `j` units above it are condensed. Otherwise no unit is condensed.

With the defaults (`rstar = 1.55`, `kmax = 20`) a purely Gaussian bulk of 1000 units is flagged as condensed in
about 0.1% of the samples, whatever its scale.

## Starting procedure
The program decides how to start from the content of the run folder, and prints its choice at the top of the
output.

- **Restart.** If the folder holds `trainLoss.npy`, `testLoss.npy` and `checkpoint.pkl`, the chain continues from
  the checkpoint and appends to the same files. The trajectories are those an uninterrupted run would have
  produced. Rows written after the last checkpoint by a run stopped in the middle of a stint are removed first.
  A larger `--epochs` extends a run that had finished. `parameters.json` records every restart.
- **Start from scratch**, in every other case. `--fresh` forces it also when a checkpoint exists.

A run stopped by the walltime of a cluster is therefore continued by submitting the same command again.

An output that is requested for the first time on a restart (for example `readoutMean.npy` when `--saveReadouts`
is added) begins at the restart. Its rows are the last samples of the chain and must be aligned to the end of
`trainLoss.npy`.

### Initial configuration
A start from scratch uses the default initialization of NumPyro (every weight uniform in (−2, 2)), or, with
`--initFrom <run folder>`, the `lastConfig.npz` of another run. That run must have the same `N0`, `N1`, `L` and
the same sampler (`--collapsed` or not). Task, labels and activation are checked against its `parameters.json`.
The warmup is then run as usual on the data of the new run.

`--initFrom` is meant for large `P`, where a chain started from the default initialization can remain far from
the posterior because the mass matrix is adapted before the chain has reached it. Starting from the last
configuration of the same task at a smaller `P` avoids this.

The name of a run started with `--initFrom` ends with `_init_P_<P of that run>`, so it has its own folder.
On a restart `--initFrom` is ignored, and the chain continues from its own checkpoint.
