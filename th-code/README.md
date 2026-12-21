# th-code: two-fluid kernel renormalization at fixed data

Theory prediction for the one-hidden-layer Bayesian network sampled by `../hmc-code`,

```
f(x) = N1^(-1/2) Σ_i v_i σ(w_i · x / √N0),     w_i ~ N(0, 1/λ0),   v_i ~ N(0, 1/λ1),
```

with a Gaussian likelihood of variance `T`, on a given training set. It implements the Gaussian closure of
*Two-Fluid Kernel Renormalization: Feature Learning as Condensation of Hidden Units in Bayesian Networks*
(Supplemental Material, Sec. S3): a bulk of normal units described by kernel renormalization (KR), `m` condensed
units, and the occupation `m*` chosen from the free energies `F(m)` of the sectors.

One command is one run over a list of points `(N1, P)`. All the parameters are given on the command line.
`main.py` creates the run folder `../th-runs/<name>/`, writes `parameters.json` there and saves every point as
soon as it is computed. At every point it computes three predictions on the same data and saves them in separate
files:

- `iw`: infinite width (the Gaussian process with the NNGP kernel);
- `kr`: kernel renormalization (the sector with no condensed unit);
- `2fkr`: two-fluid kernel renormalization.

## Files
- `main.py`: the run. `python main.py -h` lists the options.
- `theory_2FKR.py`: the theory, in the class `FC_1HL_2FKR` (one hidden layer only).
- `kernels.py`: the NNGP kernels of erf and ReLU, and the activations with their derivatives.
- `data.py`: the datasets. It is the same file as in `../hmc-code`, so the theory is computed on the examples,
  the normalization and the ±1 labels of the HMC runs. The tasks are described in `../hmc-code/README.md`.
- `2fkr-closure-search.md`: the initial conditions and the optimization that give the condensed directions
  (step 2 of the closure), with all the numerical settings.

The environment is `../condensate-env.yml`. Its installation is described in `../README.md`.

## Run
```
conda activate condensate-env
python main.py --task mnist --labels 4 9 --N1 1000 --P 500 1000 2000 4000          # N1 fixed, P changes
python main.py --task mnist --labels 0 1 --N1 250 500 1000 2000 --P 1000           # P fixed, N1 changes
python main.py --task mnist --labels 4 9 --N1 500 1000 2000 --P 1000 2000 4000     # P / N1 = 2 fixed
python main.py --task cifar --labels 0 1 --N0 3072 --N1 1000 --P 1000 2000 --act relu
python main.py --task fashion --labels 1 9 --N1 1000 --P 2000 --maxM 0             # infinite width and KR only
```
`--N1 a1 a2 a3 …` and `--P b1 b2 b3 …` are the couples `(a1, b1), (a2, b2), (a3, b3), …`. A single value of
`--N1` or of `--P` is repeated for all the couples.

With `--maxM 0` only the infinite width and KR are computed, and the `2fkr` files repeat `kr`. The same command
without `--maxM 0` later adds the 2F-KR to those points.

### Options

| group | option | default | meaning |
|---|---|---|---|
| network | `--N0` | 784 | input dimension (784 MNIST and Fashion-MNIST, 3072 or 1024 CIFAR-10) |
| | `--N1` | 1000 | hidden units: one value per point, or a single value |
| | `--l0`, `--l1` | 1, 1 | prior precisions `λ0` (hidden weights) and `λ1` (readouts) |
| | `--T` | 0.05 | temperature (variance of the likelihood) |
| | `--act` | `erf` | activation: `erf` or `relu` |
| data | `--task` | `mnist` | `mnist`, `fashion`, `cifar`, `single_index`, `linear`, `synthetic_1hl` |
| | `--labels` | 4 9 | the two classes (smaller label → −1, larger → +1) |
| | `--P` | required | training examples: one value per point, or a single value |
| | `--Pt` | 1000 | test examples |
| | `--dataSeed` | 1234 | seed of the data subset, or of the teacher |
| | `--teacherAct` | `--act` | nonlinearity of the `single_index` teacher |
| | `--dataDir` | `../data` | folder of the datasets (downloaded there if missing) |
| theory | `--maxM` | 12 | largest number of condensed units explored |
| | `--patience` | 2 | stop after this many consecutive sectors with `F(m)` below the best one |
| | `--nSamples` | 96 | samples of the condensed weights |
| | `--nJoint` | 3 | candidates of a new unit that are relaxed together with the other units |
| | `--nParents` | 2 | solutions of the sector `m − 1` from which the sector `m` is built |
| | `--nRandom` | 2 | random starts of the annealed search of a new unit |
| | `--nDirect` | 32 | random starts of a new unit without tilt |
| | `--nHop` | 12 | restarts around the best start of a new unit |
| | `--thr` | 3 | a unit is condensed if its readout exceeds `thr` prior standard deviations |
| | `--seed` | 0 | seed of the random starts and of the samples |
| run folder | `--runsDir` | `../th-runs` | where the run folders are created |
| | `--tag` | `2fkr` | second part of the run name |
| | `--fresh` | off | recompute the points already in the folder |
| | `--point` | none | compute only the `i`-th couple of the lists (0, 1, …) |
| | `--collect` | off | only rebuild the output arrays from the points in the folder |
| | `--threads` | all cores | number of threads (default on a cluster: `SLURM_CPUS_PER_TASK`) |
| messages | `--quiet` | off | terminal: only the lines that open and close a point, and its results |
| | `--verbose` | off | terminal: also every step of the search |
| | `--log` | `output.txt` | name of the log file in the run folder |
| | `--color` | `auto` | colours of the terminal lines: `auto`, `always`, `never` |

### Name of a run
The name starts with what is kept fixed along the points:

| name | fixed | changes | x axis of the outputs |
|---|---|---|---|
| `NFix-2fkr-<task>_…_N1_<N1>_…` | `N1` | `P` (also a single couple) | `P` |
| `PFix-2fkr-<task>_…_P_<P>_…` | `P` | `N1` | `N1` |
| `alphaFix-2fkr-<task>_…_alpha_<P/N1>_…` | `P / N1` | `N1` and `P` | `N1` |
| `NPlist-2fkr-…_N1_a1-a2-…_P_b1-b2-…` | nothing | both | `P` |

The rest of the name is that of the HMC runs, `<task><labels>_<act>_N0_<N0>_…_L_1_l0_<λ0>_l1_<λ1>_…_Pt_<Pt>_T_<T>`,
for example `NFix-2fkr-mnist49_erf_N0_784_N1_1000_L_1_l0_1.0_l1_1.0_Pt_1000_T_0.05`. A suffix is added for the
options that change the result when they are not the default: `_teacher_<act>`, `_thr_<thr>`,
`_dataSeed_<seed>`, `_seed_<seed>`.

The numerical options (`maxM`, `patience`, `nSamples`, `nJoint`, `nParents`, `nRandom`, `nDirect`, `nHop`) are not
in the name. They are saved with every point, together with the version of `theory_2FKR.py`. Commands with the
same name share the run folder, and their points accumulate there.

## Output of a run
All the files are in `../th-runs/<name>/`. The arrays have one column per point, ordered along the x axis.

- `parameters.json`: the parameters, the command lines and the points.
- `trainLoss-iw.npy`, `testLoss-iw.npy`: infinite width. Rows `[x, mse, bias, variance, N1, P]`.
- `trainLoss-kr.npy`, `testLoss-kr.npy`: KR. Rows `[x, mse, bias, variance, N1, P]`.
- `orderParams-kr.npy`: rows `[x, Q_KR, N1, P]`.
- `trainLoss-2fkr.npy`, `testLoss-2fkr.npy`: 2F-KR. Rows `[x, mse, bias, variance, N1, P]`.
- `trainLossBand-2fkr.npy`, `testLossBand-2fkr.npy`: the losses of the sectors next to `m*`. Rows
  `[x, mse(m* − 1), mse(m*), mse(m* + 1), N1, P]`, with `nan` where the sector does not exist.
- `orderParams-2fkr.npy`: rows `[x, Q_KR, Q of the sector m*, m*, N1, P, F(m*), number of sectors]`.
- `readouts-2fkr.npy`: the readouts of the two fluids, in units of the prior standard deviation. Rows
  `[x, σ_v KR, σ_v 2F-KR, 1/(1+M) KR, 1/(1+M) 2F-KR, N1, P, largest |u_a|, smallest |u_a|]`. The 2F-KR entries
  are those of the sector `m*`, and the last two are `nan` if `m* = 0`.
- `sectors-2fkr.json`: for every point and every sector, `F(m)`, `Q_m`, the losses, the condensed readouts, the
  bulk readouts, the norms of the condensed weights and the basins.
- `points/N1_<N1>_P_<P>.json`, `.npz`: everything about one point. The `.npz` file holds the condensed directions
  of every sector.
- `output.txt`: the log of the run (see "Messages").

In all the loss files `mse = bias + variance`, the two parts of the squared error of the Bayesian predictor
averaged over the examples. All the 2F-KR quantities (losses, `Q`, readouts) are those of the sector `m*` alone.
The sectors are not averaged.

Reading the results:
```python
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

d = "../th-runs/<name>/"
iw, kr, fk = (np.load(d + f"testLoss-{s}.npy") for s in ("iw", "kr", "2fkr"))
plt.plot(iw[0], iw[1]);  plt.plot(kr[0], kr[1]);  plt.plot(fk[0], fk[1])      # x, mse  ([2] bias, [3] variance)

# sorted readouts of the point j: condensed units, then the bulk
s = json.load(open(d + "sectors-2fkr.json"))[j]
sec = s["sectors"][s["mStar"]];  m, N1 = sec["m"], s["N1"]
i = np.arange(1, N1 - m + 1)
bulk = sec["bulk"]["sigma_v"] * norm.ppf(1 - (i - 0.5) / (2 * (N1 - m)))
plt.loglog(1 + np.arange(m), sorted(np.abs(sec["readouts"]))[::-1], "^");  plt.loglog(m + i, bulk, "--")
```

## Starting procedure
The points already in the run folder are not computed again. This makes a run restartable and extendable:

- A run that was interrupted is completed by giving the same command again. A point that was interrupted restarts
  from the last sector it had found: the directions of every sector are saved in `points/…_partial.npz` as soon
  as they are found.
- New couples with the same name are added to the same folder and to the same arrays.
- `--fresh` recomputes the points of the command.
- A point found in the folder that was computed with other numerical options, or with another version of
  `theory_2FKR.py`, is kept and a note is printed. `--fresh` recomputes it.
- A point found in the folder without the infinite-width prediction gets it added. The rest of the point is kept.

`--point i` computes only the `i`-th couple. `--collect` computes nothing: it rebuilds the arrays from the points
found in the folder.

## Messages
The terminal gets a few lines per point:
```
 run folder : ../th-runs/NFix-2fkr-mnist49_erf_N0_784_N1_100_L_1_l0_1.0_l1_1.0_Pt_1000_T_0.05
 log        : output.txt in the run folder (every step of the search is written there)
 points     : (100, 300)
 to do      : 1 to compute, 0 point(s) already in the folder

== N1 = 100, P = 300  (alpha = 3)  point 1 of 1 ==
   data: x (300, 784), y (300,) (mean 0.073), xt (1000, 784)  [0.6s]
   kernel + eigendecomposition (300 x 300) in 0.0s
   KR saddle: Q = 1.90785
   sector m = 1: F = 56.17, Q = 0.4278, readouts [11.2]  (3s)
   sector m = 2: no condensed solution (a unit returns to the prior / |u| < 3) -> stop
                           test     train       Q
   infinite width       0.28130   0.07641       1
   KR                   0.32483   0.05989  1.9078
   2F-KR, m* = 1        0.24029   0.04196  0.4278   F = [ 0.  56.2]   readouts [11.2]
== N1 = 100, P = 300  finished in 8 s  (total 8 s) ==
```
(the output of `python main.py --task mnist --labels 4 9 --N1 100 --P 300`).

- Blue: the line that opens a point.
- Red: the line that closes a point, and the last line of the run. A point that fails is closed by a line with
  `FAILED` and the error. The run then goes on with the next point and returns the exit code 1 at the end. The
  same command later computes only the points that failed.
- Yellow: the results of the point (test loss, train loss and `Q` of the three predictions, `m*`, `F(m)` of every
  sector, condensed readouts in prior standard deviations) and what needs attention, such as a search that goes
  back to a previous sector or a note on a point found in the folder.

Everything is also written, without colours, in a file of the run folder. This includes every step of the search:
all the starts of a new unit, the relaxations of all the units together, the closure of every candidate and the
solutions with fewer units.

- `output.txt`: the log of a normal command. The file is appended, and every command begins with a line of `=`
  followed by the time and the command. `--collect` adds the table of all the points.
- `output_N1_<N1>_P_<P>.txt`: the log of a command with `--point i`, so that tasks running in parallel do not
  write the same file. On the terminal such a command prints only the lines of its point, each beginning with
  `[N1, P]`.
- `--log NAME`: another name, for two commands working in the same folder at the same time.

Colours are used only when the output is a terminal (`--color auto`; the variable `NO_COLOR` is respected).

## Parallel runs and cost
The points of a run are independent and can be computed in parallel, one task per couple. A job script runs
`python main.py <options> --point i` for every `i` at the same time, and at the end
`python main.py <options> --collect`. Every task writes its own log. On a SLURM cluster the number of threads of
a task is taken from `SLURM_CPUS_PER_TASK`, unless `--threads` is given.

Couples with the same `P` share the kernel and its eigendecomposition when they are computed by the same command,
so a `PFix` run is better computed as a single task.

Memory: a few `P × P` arrays in double precision (`8 P²` bytes each).

Time: one eigendecomposition of the `P × P` kernel, then a cost that grows as `P² m` for each evaluation of the
objective in the sector `m`. The total depends mostly on how many sectors are explored and on the activation,
since the search of a new unit is longer with ReLU. On a laptop with 10 threads, a point with `N1 = 1000` takes less than a
minute when no unit condenses, a few minutes for Fashion-MNIST 1 vs 9 with erf at `P = 6000`, and more than an
hour for MNIST 4 vs 9 with ReLU at `P = 4000`.

## What is computed
The partition function is written as `Z = Σ_m binom(N1, m) Z_m`, where in the sector `m` there are `m` condensed
units, treated explicitly, and `N1 − m` normal units, treated with KR. With `K` the NNGP kernel and
`A(Q) = T 1 + Q K / λ1`, everything is computed in the eigenbasis of `K`, where `A(Q)` is diagonal for every `Q`.

0. **Infinite width.** The Gaussian process with the kernel `K / λ1`, that is KR at `Q = 1`. It does not depend
   on `N1`.
1. **KR sector.** `Q_0` minimises `S_KR(Q) = Q − log Q + [log det A + yᵀA⁻¹y] / N1`, and `F(0) = 0`.
2. **Directions.** For `m = 1, 2, …` the condensed directions `w̄_a` and `Q` maximise
   `R_m(W; Q) − λ0 |W|² / 2 + log γ_{N1−m}(Q) − ½ [log det A + yᵀA⁻¹y]`, with
   `R_m = ½ bᵀ(1 + M)⁻¹b − ½ log det(1 + M)`, `b_c = φ_cᵀA⁻¹y / √(λ1 N1)`, `M_cd = φ_cᵀA⁻¹φ_d / (λ1 N1)`,
   `φ_c = σ(X w_c / √N0)` and `log γ_n(Q) = log c_n + (n/2) log Q − N1 Q / 2`, `c_n = (N1/2)^(n/2) / Γ(n/2)`.
   The objective is not concave. The sector `m` is built from the solutions of the sector `m − 1` by adding one
   unit, from many initial conditions. A solution is discarded if one of its units is not condensed: back at the
   prior (`λ0 |w_a|² < 10⁻³ N0`) or with a readout `|u_a| < thr`, where `u = (1 + M)⁻¹ b`. The procedure is
   described in `2fkr-closure-search.md`.
3. **Fluctuations.** Independent Gaussians `q_a = N(w̄_a, Σ_a)` with `Σ_a⁻¹ = λ0 1 + XᵀΛ_aX / N0` and
   `Λ_a = u_a² S_a A⁻¹ S_a / (λ1 N1) + diag[−c_N u_a σ''(h_a) r]_+`, where `S_a = diag σ'(h_a)`,
   `r = A⁻¹(y − f*)`, `c_N = 1/√(λ1 N1)` and `[·]_+` sets the negative entries to zero. They give the bound
   `log Z_m ≥ L_m = ⟨R_m⟩_q − Σ_a KL(q_a ‖ prior)`. The average `⟨R_m⟩_q` is a Monte Carlo estimate over
   `nSamples` joint samples, in antithetic pairs and with the same random numbers for every `Q`.
4. **Bulk.** At fixed `q`, `Q_m` maximises `log γ_{N1−m}(Q) − ½ [log det A + yᵀA⁻¹y] + L_m(Q)`.
5. **Occupation.** `F(m) = log(number of assignments) + E_m − E_0`, where `E_m` is the maximum of step 4 and
   the number of assignments is `N1! / [(N1 − m)! Π_c k_c!]`, with `k_c` the number of condensed units in the
   basin `c` (units whose features have `|cos| > 0.9`), times `2^m` for an odd activation. Steps 3 and 4 are
   evaluated on every solution of step 2, and the one with the largest `F` defines the sector. The occupation is
   `m* = argmax_m F(m)`.
6. **Predictor.** For every sample of `q`, the Gaussian process with the kernel
   `K_R = Q_m K / λ1 + Σ_c φ_c φ_cᵀ / (λ1 N1)`. Averaged over the samples it gives the bias `(y − ⟨Γ⟩)²` and the
   variance `⟨σ²⟩ + Var(Γ)` at every example. The reported losses are those of the sector `m*`. The weights
   `π_m ∝ e^{F(m)}` are saved in `sectors-2fkr.json` as a diagnostic and enter no observable.
7. **Bulk readouts.** In the sector `m` the conditional readout means of the bulk units, `v̄_i √λ1`, are Gaussian
   across the units with variance `σ_v² = Q_m − 1/(1 + M)`, where `M = tr(A⁻¹K) / (λ1 N1)` at `Q_m`, and
   `1/(1 + M)` is their thermal variance.

## Use from Python
`FC_1HL_2FKR` can be used directly:
```python
from theory_2FKR import FC_1HL_2FKR

gp = FC_1HL_2FKR(N1=1000, T=0.05, l0=1.0, l1=1.0, act="erf")
gp.preprocess(Xtrain, Ytrain)            # NNGP kernel and its eigendecomposition
gp.computeTestsetKernels(Xtest)          # optional, before optimize()
gp.optimize()                            # KR, then the sectors m = 1, 2, ... and the occupation m*
gp.predict(Xtest)                        # predictor of the sector m*; sector=m, "kr" or "iw" for the others
mse, bias, variance = gp.averageLoss(Ytest)
gp.mStar, gp.optQ, gp.F                  # occupation, Q of the sector m*, F(m) of every sector
gp.readout_spectrum()                    # sorted readouts of the two fluids
```
By default it prints every step. Assigning a function `gp.report(msg, kind)` redirects the messages
(`kind` is `detail`, `info`, `summary` or `important`).
