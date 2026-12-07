# th-code — two-fluid kernel renormalization (2F-KR) at fixed data, one command per run

Theory prediction for the Bayesian one-hidden-layer network sampled by `../hmc-code`, after *Two-Fluid Kernel
Renormalization: Feature Learning as Condensation of Hidden Units in Bayesian Networks*, Letter and Supplemental
Material of 2026-12-01 ("Eq. (n)" = Letter, "(Sn)" = Supplemental Material; fixed data only, no data average):
KR bulk + `m` condensed units, occupation `m*` from the sector free energies. Same working scheme as `hmc-code`:
all parameters on the command line, `main.py` creates the run folder `../th-runs/<name>/` with `parameters.json`
and saves the results there; on the terminal it prints a few coloured lines per point, the full log is a file of
the run folder (`output.txt`, see "Terminal and log files").
One run = a list of couples `(N1, P)`; at every couple it computes three predictions on the same data and saves
them in different files: infinite width (`iw`), kernel renormalization (`kr`) and two-fluid KR (`2fkr`).

## Files
- `main.py` — the run (`python main.py -h` lists the options).  2026-12-03: the `(ρ, κ)` closure and the `--s` scan
  were removed (the paper has neither); the results of the closure are unchanged.
- `theory_2FKR.py` — the theory: class `FC_1HL_2FKR` with the deepbays interface
  (`preprocess` / `optimize` / `predict` / `averageLoss`, plus `readout_spectrum`). One hidden layer only.
- `kernels.py` — NNGP kernels (erf, relu; deepbays conventions) and activations with their derivatives.
- `data.py` — identical to `hmc-code/data.py`: same subsets, normalization and ±1 labels as the HMC runs.
- `jobSetup.ipynb` — writes the SLURM scripts `sbatch/<name>.bash` for the CPU partition.
- `tests/` — `test_components.py` (every formula against dense / Monte Carlo / grid references),
  `test_main.py` (the command line, the naming and the output files), `run_point.py` (one point, verbose),
  `paper_tables.py` (one MNIST point of Tables S1–S2 of the paper on the paper's own subsets, which are not those
  of `data.py`), `README-validation.md` (results against HMC and against the tables of the paper).

## Run
```
conda activate for-numpyro                                   # numpy, scipy, torch, torchvision
python main.py --task mnist --labels 4 9 --N1 1000 --P 500 1000 2000 4000         # N fixed, P changes
python main.py --task mnist --labels 0 1 --N1 250 500 1000 2000 --P 1000          # P fixed, N changes
python main.py --task mnist --labels 4 9 --N1 500 1000 2000 --P 1000 2000 4000    # alpha = P/N1 = 2 fixed
python main.py --task mnist --labels 4 9 --N1 1000 --P 500 1000 2000 4000 --maxM 0   # infinite width and KR only
```
(after `--maxM 0` the `2fkr` files repeat `kr`; the same command without it later adds the 2F-KR to those points.)
`--N1 a1 a2 a3 ...` and `--P b1 b2 b3 ...` are the couples `(a1, b1), (a2, b2), (a3, b3), ...`; a single value of
`--N1` or of `--P` is repeated. The run name starts with what is fixed:

| name | fixed | changes | x axis of the outputs |
|---|---|---|---|
| `alphaFix-2fkr-<task>_..._alpha_<P/N1>_...` | `P / N1` | `N1` and `P` | `N1` |
| `NFix-2fkr-<task>_..._N1_<N1>_...` | `N1` | `P` (also a single couple) | `P` |
| `PFix-2fkr-<task>_..._P_<P>_...` | `P` | `N1` | `N1` |
| `NPlist-2fkr-..._N1_a1-a2-.._P_b1-b2-..` | nothing | both | `P` |

The rest of the name is the one of the HMC runs (`<task><labels>_<act>_N0_.._L_1_l0_.._l1_.._Pt_.._T_..`), followed
by what changes the result when it is not the default: `_thr_..`, `_dataSeed_..`, `_seed_..`. The numerical options (`maxM`, `patience`, `nSamples`, `nJoint`, `nParents`,
`nRandom`, `nDirect`, `nHop`) are not in the name: they are saved with every point together with the version of
`theory_2FKR.py`, and a note is printed when a point found in the folder was computed with different ones
(points computed before the present version, `2026-12-01c`, are reported in this way; `--fresh` recomputes them).

## Output of a run (`../th-runs/<name>/`)
Arrays with one column per point, ordered along the x axis; the first four rows are those of the `kr-` / `iw-`
files written by the deepbays scripts.
- `parameters.json` — the parameters, the command line(s) and the couples.
- `trainLoss-iw.npy`, `testLoss-iw.npy` — infinite width: the GP with the NNGP kernel `K/λ1` (KR at `Q = 1`; it does not
  depend on `N1`): rows `[x, mse, bias, variance, N1, P]`.
- `trainLoss-kr.npy`, `testLoss-kr.npy` — KR (sector `m = 0`): rows `[x, mse, bias, variance, N1, P]`.
  `orderParams-kr.npy` — rows `[x, Q_KR, N1, P]`.
- `trainLoss-2fkr.npy`, `testLoss-2fkr.npy` — 2F-KR with the clipped-curvature closure of the paper (S21), same rows.
  `mse = bias + variance` of the Bayesian predictor; the sectors are weighted with `e^F(m)` (in practice `m*`).
- `trainLossBand-2fkr.npy`, `testLossBand-2fkr.npy` — rows `[x, mse(m*−1), mse(m*), mse(m*+1), N1, P]`: the band of
  Fig. 2 of the Letter (`nan` where the sector does not exist).
- `orderParams-2fkr.npy` — rows `[x, Q_KR, Q_2FKR (sector m*), m*, N1, P, F(m*), number of sectors]`.
- `readouts-2fkr.npy` — the readouts of the two fluids in units of the prior standard deviation (Eq. 4): rows
  `[x, σ_v KR, σ_v 2F-KR (sector m*), 1/(1+M) KR, 1/(1+M) 2F-KR, N1, P, largest |u_a|, smallest |u_a|]`. The
  conditional readout means of the bulk units are `N(0, σ_v²)` across the units, `σ_v² = Q_m − 1/(1+M)`; `1/(1+M)`
  is their thermal variance; `|u_a|` are the condensed readouts of the sector `m*` (`nan` if `m* = 0`).
- `sectors-2fkr.json` — for every point, every sector: `F(m)`, `Q_m`, losses, readouts `|u_a|`, bulk readouts,
  norms, basins, ...
- `points/N1_<N1>_P_<P>.json`, `.npz` — one point (`.npz`: the directions `W0` of every sector).
- `output.txt` — the log of the run, written by `main.py` ("Terminal and log files" below);
  `output_N1_<N1>_P_<P>.txt` — the log of a command with `--point i`.

Starting procedure (printed at the top of the output): points already in the folder are skipped (`--fresh`
recomputes them; a point saved before the infinite width was added gets it added by running the same command
again, the rest of the point is kept), and an interrupted point restarts from the last sector it had found (the directions of every
sector are saved in `points/..._partial.npz` as soon as they are found). A job killed by the walltime is
therefore completed by submitting it again, and new couples on the same line (same fixed quantity) are added to
the same folder and to the same arrays.
`--point i` computes the `i`-th couple only, `--collect` rebuilds the arrays from the points in the folder.

Reading the results:
```python
iw = np.load("../th-runs/<name>/testLoss-iw.npy")
kr = np.load("../th-runs/<name>/testLoss-kr.npy");  fk = np.load("../th-runs/<name>/testLoss-2fkr.npy")
bd = np.load("../th-runs/<name>/testLossBand-2fkr.npy")
plt.plot(iw[0], iw[1]);  plt.plot(kr[0], kr[1]);  plt.plot(fk[0], fk[1])    # x, mse  ([2] bias, [3] variance, [4] N1, [5] P)
plt.fill_between(bd[0], np.nanmin(bd[1:4], 0), np.nanmax(bd[1:4], 0), alpha=.3)       # sectors m* - 1, m*, m* + 1

# sorted readouts of one point, as in Fig. 1(c) of the Letter (prior standard deviations)
from scipy.stats import norm
s = json.load(open("../th-runs/<name>/sectors-2fkr.json"))[j];  sec = s["sectors"][s["mStar"]];  m, N1 = sec["m"], s["N1"]
i = np.arange(1, N1 - m + 1)
bulk = sec["bulk"]["sigma_v"] * norm.ppf(1 - (i - .5) / (2 * (N1 - m)))               # bulk ranks 1 ... N1 - m
plt.loglog(1 + np.arange(m), sorted(np.abs(sec["readouts"]))[::-1], "^");  plt.loglog(m + i, bulk, "--")
```

## Terminal and log files
The terminal gets a few lines per point:
```
== N1 = 1000, P = 2000  (alpha = 2)  point 1 of 1 ==                                       blue
   data: x (2000, 784), y (2000,) (mean -0.015), xt (1000, 784)  [3.6s]
   kernel + eigendecomposition (2000 x 2000) in 1.0s
   KR saddle: Q = 1.25446
   sector m = 1: F = 18.53, Q = 1.1577, readouts [10.2]  (21s)
   sector m = 2: a solution with 1 unit(s) found here has F = 279.78, above F(1) = 18.53 -> back to the sector m = 1      yellow
   sector m = 1: F = 279.78, Q = 0.7263, readouts [23.2]  (43s)
   sector m = 2: F = 257.66, Q = 0.7193, readouts [15.3 14.4]  (66s)
   sector m = 3: F = 12.25, Q = 1.1427, readouts [5.9 5.9 6. ]  (88s)
                           test     train       Q                                          yellow
   infinite width       0.14500   0.05493       1
   KR                   0.14791   0.05162  1.2545
   2F-KR, m* = 1        0.12008   0.03205  0.7263   F = [  0.  279.8 257.7  12.2]   readouts [23.2]
== N1 = 1000, P = 2000  finished in 1 min 34 s  (total 1 min 34 s) ==                      red
```
- blue: a point `(N1, P)` begins;
- red: a point is finished (with its time) or `FAILED` (with the error; the traceback goes to the log, the run goes
  on with the next point and at the end returns the exit code 1; the same command then computes only the
  points that failed), and the last line of the run;
- yellow: the results of the point (test and train loss of the three predictions, `Q`, `m*`, `F(m)` of every
  sector, condensed readouts in prior standard deviations) and what needs attention: a search that goes back to
  a previous sector, the notes on the points found in the folder, a checkpoint found, warnings.

Everything, including every step of the search (all the starts of a new unit, the joint relaxations, the closure
of every candidate, the solutions with fewer units), the parameters, the bias / variance of the losses and the
bulk readouts, is written without colours in the run folder:
- `output.txt` — a normal command; the file is appended, every command begins with a line of `=`, the date and
  the command. `--collect` adds the table of all the points there.
- `output_N1_<N1>_P_<P>.txt` — a command with `--point i` (the parallel tasks of an sbatch script cannot write
  the same file); on the terminal it prints only the lines of its point, each beginning with `[N1, P]`, since
  the tasks share the SLURM report file.
- `--log NAME` — another name, for two commands at work in the same folder at the same time (the single-task
  sbatch scripts use `output_<couples>.txt`).

`--quiet`: only the lines that open and close a point and its results. `--verbose`: every step also on the
terminal. `--color auto | always | never`: colours only when the output is a terminal (default; `NO_COLOR` is
respected), always (e.g. through `less -R`), never. The files never contain colour codes.
`theory_2FKR.py` used directly (`tests/run_point.py`, `tests/paper_tables.py`) prints every step, as before; a
function `gp.report(msg, kind)` receives the messages instead (`kind`: `detail`, `info`, `summary`, `important`).

## Cluster (CPU partition)
`jobSetup.ipynb`: cluster settings, the defaults of `main.py`, the list of jobs (`command(N1=[...], P=[...])`),
then one script per job, `sbatch/<name>__<couples of the job>.bash`, and `sbatch/submit_all.bash`. Following the
CPU prototype, a script asks for one task per couple and runs them in parallel with
`srun ... python3 main.py <options> --point $i &`, then `wait` and a final `--collect`. The scripts redirect
nothing: every task writes its log `<folder>/output_N1_<N1>_P_<P>.txt`, and the SLURM report `report/<job>.o<id>`
gets the few terminal lines of all the tasks (without colours) and any error message. `PFix` runs (and `parallelPoints = False`) use a single task, because the couples with the
same `P` share the kernel and its eigendecomposition. Threads of a task = `--cpus-per-task`.
Jobs on the same line share the run folder (their points accumulate) but have different scripts and logs.
If the tasks of a job run one after the other instead of together (recent SLURM versions; the report file
says "Job step creation temporarily disabled"), set `srunOptions = "--exact"` in the notebook.

Memory of a point: about `4 · 8 · P²` bytes at the peak (0.5 GB at `P = 4000`, 5 GB at the full MNIST pairs).
Time on one core with erf: half a minute at `P = 1000`, a minute at `P = 2000`, about ten minutes at `P = 4000`;
with relu about ten minutes at `P = 2000` and an hour at `P = 4000` (the relaxations of all the units together are
the slow part). The cost of a sector grows as `P² m`.

## What is computed (`theory_2FKR.py`)
`Z = Σ_m binom(N1, m) Z_m` (Eq. 1, S6): `m` condensed units exactly, `N1 − m` normal units with KR.
1. **KR**: `Q_0` minimises `S_KR(Q) = Q − log Q + [log det A + yᵀA⁻¹y]/N1`, `A = T + Q K/λ1` (Eq. 2), in the eigenbasis
   of `K`; the saddle `1/Q = 1 + M − s²` is solved to machine precision.
2. **Directions** of the sector `m` (zero-fluctuation solution `W⁰`): maximise
   `R_m(W;Q) − λ0|W|²/2 + log γ_{N1−m}(Q) − ½[log det A + yᵀA⁻¹y]` over `W` and `Q`, from the sector `m−1` plus one
   new unit, with `R_m` of Eq. (3) and `log γ_n(Q) = log c_n + n/2 log Q − N1 Q/2`, `c_n = (N1/2)^(n/2)/Γ(n/2)`
   (S7, S9: the normalisation depends on the sector; the factor `1/Q` of the density is `O(1/N1)` in `S_KR` and
   is dropped as in Eq. 2). Starts of the new unit, at fixed old units and together with `Q`:
   - an annealed tilt `β = 8 → 4 → 2 → 1` on its reward, from the Hebbian direction `XᵀA⁻¹(y − f*)` of the
     current residual and from `--nRandom` random directions (KR is locally stable: with erf a unit started
     at the prior scale relaxes back to the prior, and the condensed branch lives at a depleted `Q`);
   - the Hebbian direction at four norms, and a copy of each unit already present;
   - `--nDirect` random directions at the prior scale without tilt (80 iterations each, the best quarter to
     the end), then `--nHop` restarts around the best candidate found so far (`w → 0.8 w + 0.6 |w| ξ`). These
     are for relu, whose objective is piecewise smooth with many maxima of different height (units active
     on different subsets of the examples): the annealed and the Hebbian starts reach the low ones, one
     random start in eight the highest group, and the restarts climb inside it. With erf they cost nothing.

   The `--nJoint` best distinct candidates, and the `--nJoint` best ones among the starts of the paper when they
   are not already there, are relaxed jointly with all the units (L-BFGS; with relu a relaxation stops when it
   gains less than `10⁻³` in 30 iterations). The sector `m` is built in this way from the best solution of the
   sector `m−1` and from the next one if it is within 30 nats of its `F` (`--nParents 2`): the best solution with
   `m` units is not always the best one with `m−1` units plus a new one (4 vs 9, erf, `P = 4000`: the second
   parent gives `F(2)` 9 nats above the first). For the same reason the *line of the paper* — the solutions
   obtained from KR with the starts of the paper only, sector after sector — is always continued (with those
   starts) even when it is not among the best ones: a sector is then never below what the search of the paper
   finds in the same run, and the extra starts can only raise `F(m)`.
   *Backward moves*: a joint relaxation in which some units return to the prior, and the solution of a sector
   without one of its units, are solutions with fewer units. When one of them has an `F` more than 5 nats
   above the solution of its own sector, that sector is replaced and the search goes back to it (the log says
   "back to the sector m = k"). This is how the dominant solution is found when the starts cannot reach it: on
   Fashion-MNIST 5 vs 9 one saturated unit classifies the training set (`λ0|w|²/N0 ≈ 0.6–1.1`, readout 23–30 prior
   standard deviations), all the starts of a first unit end on a much weaker one, and the strong one appears
   only while a second unit is searched (`tests/README-validation.md`, Sec. 10).
   A solution is discarded if one of its
   units is not condensed: back to the prior (`λ0|w|² < 10⁻³ N0`) or with a readout inside the prior,
   `|u_a| < --thr = 3` prior standard deviations — the definition of a condensed unit of the paper and of
   `hmc-code --thr`. Without the second rule the weak stationary points of relu (`|u| ≈ 0.2`) are counted as
   condensed units and collect `log N1` each. The search stops at the first sector without a condensed solution.
3. **Fluctuations**: independent Gaussians `q_a = N(w̄_a, Σ_a)`, `Σ_a⁻¹ = λ0 + XᵀΛ_aX/N0` (S19), bound
   `L_m = ⟨R_m⟩_q − Σ_a KL(q_a‖μ0)` (S17) with 96 joint samples (antithetic, common random numbers), with the
   clipped-curvature closure of the paper: `w̄_a = w⁰_a`, `Λ_a = u_a² S_a A⁻¹ S_a/(λ1 N1) + diag[−c_N u_a σ''(h_a) r]_+`
   (S21; no free parameter).
4. **Bulk**: `Q_m` maximises the bulk term `+ L_m(Q)` at fixed `q` (per-sector saddle, S11).
5. **Occupation**: `F(m) = log[N1!/((N1−m)! Π_c k_c!)] (+ m log 2 for erf) + E_m − E_0` (S12), `m* = argmax F`. The
   closure is evaluated on every solution found in step 2 and the one with the largest `F` (best variational
   bound) is kept. The loop stops after `--patience` sectors below the best `F`.
   *Tighter bounds* (options, default off = the paper; with both off the results are bit-identical to
   version `2026-12-01c`):
   - `--bound iw`: `L_m` is replaced by the importance-weighted bound on the same samples,
     `log (1/S) Σ_s w_s`, `w_s = e^{R_m(W_s)} μ0(W_s)/q(W_s)`, which is ≥ `L_m` in expectation and → `log Z_m` as
     `S → ∞`. It enters `Q_m`, `E_m` and `F(m)` everywhere (selection, parents, backward moves, `m*`); the
     predictor keeps the unweighted samples of `q`.
   - `--basinSum`: `F(m) = log Σ_k e^{F_k}` over the distinct condensed solutions `k` of the sector (a mixture of
     their Gaussians, `π_k ∝ e^{F_k}`; two solutions are one basin if their units match one to one with feature
     `|cos| > 0.9`), and the predictor of the sector is their mixture.
   Both add `_bound_iw` / `_basinSum` to the run name. Every sector also records `L_elbo`, `L_iw`, `sd_logw` and
   the effective sample size `ess` of the importance weights, whatever the options.
0. **Infinite width**: the GP with the NNGP kernel, `Γ = κ(x0)ᵀ(Tλ1 + K)⁻¹y`, i.e. KR at `Q = 1`
   (`gp.predict(X, sector="iw")`, available after `preprocess`).
6. **Predictor** (S13): GP with `K_R = Q_m K/λ1 + Σ_c φ_cφ_cᵀ/(λ1 N1)` for every sample, averaged over the samples:
   bias `(y − ⟨Γ⟩)²`, variance `⟨σ²⟩ + Var(Γ)`; the losses are averaged over the sectors with weights `e^F(m)`.
7. **Bulk readouts** (Eq. 4, S14–S15): in the sector `m`, `v̄_i √λ1 ~ N(0, Q_m − 1/(1+M))` with
   `M = tr(A⁻¹K)/(λ1 N1)` at `Q_m`; `gp.readout_spectrum()` gives the sorted readouts of the two fluids.

## Checks (`tests/`)
- `python tests/test_components.py` (133 checks): kernel, KR action and saddle, the normalisation of `γ_n`, the
  bulk readouts (dense and Monte Carlo), `R_m`, `b`, `M`, `u`, the joint objective and its stationarity (Hebbian
  rule, S11), the precision of (S19)–(S21), the exact Hessian of (S20), the KL, `L_m`, the per-sector saddle, the
  predictor on train and test points, the counting — all against dense linear algebra or Monte Carlo, for erf
  and relu; and the bound `L_1 ≤ log Z_1` against the exact one-unit sector integrated on a grid (`N0 = 2`).
- `python tests/test_main.py` (60 checks): couples, names, output files, restart, `--point` / `--collect`,
  the terminal lines, their colours and the log files, a point that fails, checkpoint of an interrupted point, KR columns against the formulas of `deepbays.rkgp.FC_1HL`, infinite-width
  columns against the GP with the NNGP kernel, `--maxM 0`.
- `tests/README-validation.md`: the results on MNIST against the HMC runs and against the tables of the paper,
  the reproducibility of relu, and what the debugging changed.
