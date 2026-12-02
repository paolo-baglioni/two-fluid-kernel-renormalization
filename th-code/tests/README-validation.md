# Validation of th-code (2026-12-01)

Secs. 1–2, 9 and 10 describe the present version of the code (`2026-12-01c`: the procedures of the Letter and of the
Supplemental Material of 2026-12-01 with the improved search of Sec. 9 and the backward moves of Sec. 10). Secs. 3–8 are the record of the first version
(same formulas, search of the paper): their numbers are reproduced by the present version except where Sec. 9
says otherwise. Equation numbers in Secs. 3–7 are those of the November draft.

All runs: `N1 = 1000`, `λ0 = 1`, deepbays subsets (`dataSeed 1234`), Bayesian losses (bias + variance), `--closure clip`
unless stated. "paper" in Secs. 3–5 = the draft of 2026-11-30 of *Two-Fluid Kernel Renormalization …* (Tables II, III
and Sec. IV); its MNIST subsets are not the ones of deepbays (KR differs by 0–5%), so there the comparison is
between ratios, `m*` and `Q`. Sec. 8 repeats the comparison on the paper's own subsets, digit by digit.

## 1. Formulas (`python tests/test_components.py`, 133 checks, erf and relu)
Kernel (S2) and its Monte Carlo definition; `S_KR` (Eq. 2) and the KR saddle to `1e-11`; the normalisation `c_n` of the
Gamma density (S7) by numerical integration; the bulk readouts (S14)–(S15): `M`, `s²`, `σ_v² = Q s²/(1+M) = Q − 1/(1+M)`
at the KR saddle, `⟨b²⟩ = s²` and `⟨M⟩` under the prior by Monte Carlo, `v̄√λ1 = b/(1+M)` and `1/(1+M)` against the
dense Gaussian conditional of one readout; `R_m` (Eq. 3) against `log N(y;0,A+CCᵀ) − log N(y;0,A)`; `b`, `M`, `u`, the
residual field; the joint objective, its stationarity, (S11) and the Hebbian rule `λ0 W = ∇R_m` (S16); the
precision of (S19), (S21) and the sample covariance; the exact Hessian of (S20) (the two leading terms plus a
rank-2 remainder); the KL (S17); `L_m`, `E_m`, the per-sector saddle; the predictor (S13) on test and training
points against the dense GP conditional, sample by sample; the KR predictor against the deepbays formulas; the
infinite-width predictor (`Q = 1`, before `optimize`) against the dense GP with the kernel `K/λ1`; the counting;
the backward moves (at the end no sector is improved by removing a unit from the next one; a first sector started
on purpose from a bad solution is repaired, and is not without them). Errors `1e-8` or below (Monte Carlo checks: `1e-2`).
Exact one-unit sector on a grid (`N0 = 2`): erf, `L_1 = 55.21` (clip) and `54.86` (rk) against `log Z_1 − log 2 = 55.35`
and `56.46`: the bound holds, with a gap of 0.14 and 1.6 nats; relu, a gap of 7.8 and 8.7 nats (it was 30–40 with
the first search, which stopped on a low maximum).

## 2. Command line (`python tests/test_main.py`, 60 checks)
Terminal and log files: the lines that open and close a point, its results and the final line; no step of the
search on the terminal and all of them in `output.txt` (no colour codes there); `--point` (its own log, `[N1, P]`
in front of its lines), `--collect` (table in `output.txt`), `--color always` (blue / red / yellow), `--verbose`,
`--quiet`, `--log`; a point made to fail gives the red `FAILED` line with the error, the traceback in the log, the
other points computed, exit code 1, and the same command then computes only that point.

Couples and names (`alphaFix`, `NFix`, `PFix`, `NPlist`, closure / `thr` suffixes), output files and rows (also the band
`m* ± 1` and the readouts, with `σ_v² + 1/(1+M) = Q`), KR columns against `deepbays.rkgp.FC_1HL` (Q and losses to
`1e-5`), restart, `--point`, `--collect`, `--fresh`, restart of an interrupted point from its checkpoint, the notes
for the points and the checkpoints of another version of the code, one kernel for the couples with the same `P`.
A point interrupted after its second sector and restarted gives the same `F(m)` and losses (two parents per
sector are saved in the checkpoint).
Infinite width (`trainLoss-iw.npy`, `testLoss-iw.npy`): against the GP with the NNGP kernel written out in numpy
(`1e-8`); the same at every `N1` of a `PFix` run, with KR approaching it as `N1` grows; added to a point saved
without it, the rest of the point unchanged; `--maxM 0` gives infinite width and KR only, and the same command without it then adds the 2F-KR. On MNIST 4 vs 9 erf
(`data.py`, `Pt = 1000`) the files reproduce the `iw-` points computed in October with deepbays
(`z-oldth-points`): test 0.240404, 0.187815, 0.150227 at `P = 500, 1000, 2000` against 0.240404, 0.187815, 0.150228;
train 0.077535, 0.074865, 0.067439 against 0.077536, 0.074865, 0.067440.
`jobSetup.ipynb` was executed with every example job enabled, plus two jobs on the same line and a duplicate
(distinct scripts, a warning for the couples that appear twice), and the scripts it writes were run locally
with a fake `srun` (parallel tasks, single task, two jobs sharing a folder).

## 3. MNIST 4 vs 9, erf, `T = 0.05`, against the HMC runs of `2fkr` (`Pt = 1000`, the default)
`python main.py --task mnist --labels 4 9 --N1 1000 --P 1000 2000 4000`

| P | KR test | 2F-KR test (m*) | HMC test | KR train | 2F-KR train | HMC train | Q: KR → 2F-KR |
|---|---|---|---|---|---|---|---|
| 1000 | 0.1933 | 0.1582 (1) | 0.157 | 0.0669 | 0.0500 | 0.0499 | 1.356 → 0.986 |
| 2000 | 0.1544 | 0.1179 (1) | 0.1166 | 0.0575 | 0.0406 | 0.0404 | 1.573 → 0.853 |
| 4000 | 0.1251 | 0.1015 (1) | 0.0936 | 0.0517 | 0.0434 | 0.0404 | 1.935 → 0.972 |

The KR columns coincide with the `kr-*.npy` points computed with deepbays; the HMC columns are the values of the
October runs. 2F-KR is 1% above HMC at `P ≤ 2000` and 8% at `P = 4000` (paper: 2–3% and 6–8%). At `P = 4000` the
sectors `m = 2, 3` give `0.1004, 0.0991` with `F` 13 and 22 nats below `m = 1` (paper: `m* = 2`): the occupation
is the uncertain part, as the paper says.
With all the 1991 test images: `0.1976 → 0.1643`, `0.1544 → 0.1253`, `0.1235 → 0.1066` (paper at `P = 4000`:
`0.1198 → 0.1026`, i.e. the same ratio 0.86).
Full training set (`P = 11791`, interrupted in the test environment after four sectors): `Q_KR = 2.315`,
`F(1…4) = 1082, 1201, 1319, 1383` still increasing, `Q_4 = 0.80` (paper: `m* = 7`, `Q = 0.77`).

## 4. MNIST 0 vs 1, erf, all the 2115 test images (`--Pt 3000`)
| P | KR | 2F-KR clip (m*) | Q: KR → 2F-KR | paper: KR / clip (m*) / HMC (Q_eff) |
|---|---|---|---|---|
| 1000 | 0.0383 | = KR (0) | 0.816 | no condensed unit in HMC and in 2F-KR |
| 2000 | 0.0279 | 0.0250 (4) | 0.732 → 0.664 | 0.0279 / 0.0249 (2) / 0.0242 (0.70) |
| 4000 | 0.0203 | 0.0153 (3) | 0.654 → 0.492 | 0.0199 / 0.0148 (3) / 0.0137 (0.50) |

At `P = 2000` the sectors `m = 2, 3, 4` are within 0.7 nats (`F = 10.3, 10.8, 10.9`) and give `0.0253, 0.0250,
0.0249`. `(ρ, κ)` closure (`--closure clip rk`), sector by sector: `P = 2000, m = 1`: 0.0254 (paper 0.0256, `m* = 1`);
`P = 4000, m = 2`: 0.0145, `Q = 0.49` (paper 0.0141, `m* = 2`, `Q = 0.50`). With the grid of the paper its `F(1)` at
`P = 2000` is −3.9 (best `κ` at the lower edge of the grid), so `m* = 0` there; `--rkRefine` gives `F(1) = 6.5`.

## 5. MNIST 0 vs 1, relu, `N1 = P = 1000`, `λ1 = s`, `T = 0.05/s` (Table III of the paper)
`python main.py --task mnist --labels 0 1 --act relu --N1 1000 --P 1000 --Pt 3000 --s <s>`

| s | KR: here / paper | 2F-KR clip (m*): here / paper | Q KR → 2F-KR: here / paper |
|---|---|---|---|
| 1 | 0.0396 / 0.0396 | 0.0396 (0) / 0.0396 (0) | 0.844 / 0.85 |
| 4 | 0.0211 / 0.0213 | 0.0185 (1) / 0.0188 (1) | 1.168 → 0.985 / 1.16 → 1.00 |
| 16 | 0.0151 / 0.0155 | 0.0117 (1) / 0.0118 (1) | 2.071 → 1.264 / 2.03 → 1.28 |
| 64 | 0.0126 / 0.0130 | 0.0089 (2) / 0.0090 (2) | 4.248 → 1.706 / 4.17 → 1.68 |

## 6. What the debugging changed
- A new unit searched at the KR value of `Q` finds only weak branches (4 vs 9, `P = 4000`: `J − E_0 = 246` instead
  of 753, and `F(1) = 110` instead of 585): the annealed search now moves `Q` together with the unit.
- Different solutions of step 2 differ by 10–20 nats in `F`, not always in the order of `J`: the closure is
  evaluated on the `nJoint` solutions and the largest `F` is kept.
- relu has weak stationary points of the joint objective (`λ0|w|²/N0 ≈ 0.002`, `|u| ≈ 0.2`) that passed the norm
  test and collected `log N1` each (`F = 6, 12, …` at `s = 1` with the KR loss): a unit must have `|u| > 3` prior
  standard deviations (`--thr`), at zero fluctuations and under `q`. This gives `m* = 0` at `s = 1` (relu) and at
  `P = 1000` on 0 vs 1 (erf), as in the paper.
- relu, `N0 = 2`: the landscape is a comb of `P` wedges and L-BFGS stops in one of them; only the bound is tested
  there. On MNIST the relu results reproduce Table III.

- A point at the full training set takes hours: the directions of every sector are saved as soon as they are
  found (`points/..._partial.npz`) and an interrupted point restarts from them.

## 7. Cost (1–2 cores of the test machine)
`P = 1000`: 20–90 s; `P = 2000`: 45 s; `P = 4000`: 2–5 min with erf (relu: the joint relaxations need about ten
times more iterations); `P = 11791`: 3.6 min for the kernel and its eigendecomposition, then 15–20 min per sector;
memory 4.7 GB at the peak, 2.5 GB afterwards.

## 8. The Letter and the Supplemental Material of 2026-12-01, on their own data (`python tests/paper_tables.py a b act P`)
(First version of the code; the present one is in Sec. 9.)
Fixed-data part only (no data average). The formulas are those of the November draft: Letter Eqs. (2), (3), (5) and
SM Eqs. (S1)–(S13), (S16)–(S21), the five steps of the algorithm, the counting and the predictor are what
`theory_2FKR.py` computes. New in these drafts: the bulk readouts, Letter Eq. (4) / SM (S14)–(S15) and Table S1
(not an output of `main.py`; computed in `paper_tables.py` from `Q_KR` and `Q_m*`).

Data of the drafts ("globally standardized", "the first `P` rows of each data file", all the test images): the
images of the pair in MNIST order, the first `P`, `(x − 0.1307)/0.3081`. The two constants are inferred: with them KR
gives the 16 KR entries of Table S2 at `P = 500 … 4000` (two pairs, erf and relu) to the four digits printed, and
`Q_KR` to the digits printed; with the mean / std of the pair or of the subset it does not (loss up to 2.4% off).
`data.py` (as `hmc-code`) uses instead the random subsets of deepbays, the mean / std of the subset and `Pt` test
images: `main.py` does not give the numbers of the tables.

2F-KR, `N1 = 1000`, `T = 0.05`, default options (here / Table S2; `Q` of the sector `m*`):

| case | P = 500 | 1000 | 2000 | 4000 |
|---|---|---|---|---|
| 4 vs 9 erf | 0.2585 (0) / 0.2585 (0) | 0.1713 (1), Q 0.960 / 0.1714 (1), 0.96 | 0.1360 (1), 0.839 / 0.1360 (1), 0.84 | 0.1025 (2), 0.881 / 0.1018 (2), 0.89 |
| 0 vs 1 erf | 0.0537 (0) / 0.0537 (0) | 0.0386 (0) / 0.0386 (0) | 0.0248 (3), 0.680 or 0.0249 (2), 0.687 / 0.0249 (2), 0.69 | 0.0148 (3), 0.502 / 0.0148 (3), 0.50 |
| 0 vs 1 relu | 0.0550 (0) / 0.0550 (0) | 0.0396 (0) / 0.0396 (0) | 0.0284 (0) / 0.0284 (0) | 0.0177 (1), 0.558 / 0.0177 (1), 0.56 |
| 4 vs 9 relu | 0.2467 (0) / 0.2467 (0) | 0.1927 (0) / 0.1927 (0) | 0.1390 (2), 1.265 or 0.1332 (3), 1.092 / 0.1353 (3), 1.14 | 0.1049 (3), 1.005 / 0.1023 (4), 1.11 |

Table S1 (4 vs 9, erf), `σ_v` KR / 2F-KR: `0.741 / 0.496`, `0.930 / 0.505`, `1.156 / 0.647` at `P = 1000, 2000, 4000`
(paper `0.74 / 0.50`, `0.93 / 0.51`, `1.16 / 0.65`); the readouts at the ranks 20, 100, 300, 600 agree within 0.01;
`1/Q − (1 + M − s²) ~ 1e-9` at the KR saddle (the tolerance of the minimisation of `S_KR`).

What differs from the text of the drafts:
- **`--thr`.** The algorithm of the SM discards a sector only if a unit returns to the prior (`|w|² < 1e-3 N0`); the code
  also asks `|u_a| > 3` prior standard deviations. With `thr=0.0` two of the seven points tested among those where the paper has
  `m* = 0` change: 4 vs 9 relu `P = 500` gives `m* = 5` (one unit with `|u| ≈ 3` and four with `|u| ≈ 0.2`, `F = 15.8`) and
  0 vs 1 relu `P = 2000` gives `m* = 1` (`|u| = 0.4`, `F = 2.8`); the test loss changes by less than 0.2%.
- **Near ties.** 0 vs 1 erf `P = 2000`: `F(2), F(3), F(4) = 10.1, 10.6, 10.5` in one run and `11.0, 10.5, 9.5` in another
  (`seed=1`), with a Monte Carlo error of 0.6 on `⟨R_m⟩_q` (96 samples): `m* = 2` or `3`, loss 0.0249 or 0.0248.
- **relu is not reproducible run by run.** 4 vs 9 relu `P = 2000`: the same command gives a one-unit solution with
  `J = 452` (`F(1) = −1.2`, then `m* = 2`, 0.1390) or with `J = 477` (`F(1) = 17.0`, then `m* = 3`, 0.1332): rounding
  differences send L-BFGS to different maxima of the piecewise landscape, and the four norms of the Hebbian
  start do not always reach the better one (with the norms `0.5, 1, 2, 3, 4, 6, 8` three searches out of three gave
  `J = 470–478`). On 4 vs 9 relu the code is therefore within 3% and one unit of Table S2, not on its digits
  (`P = 4000`: sector 4 gives 0.1025, `Q = 0.94`, 8 nats below sector 3). erf is stable (4 vs 9 `P = 4000` twice:
  `F(2) = 629.1, 629.8`, loss 0.1025, 0.1025).
- **`log γ_n`.** The code uses `n/2 log Q − N1 Q/2`, the form of Letter Eq. (3) and of (S11); the density (S7) has
  `Q^(n/2−1)` and a normalisation `c_m`. They would add `log(Q_0/Q_m)` (0.1–0.8) and `log c_m/c_0` (−0.001 `m = 1`, −0.016
  `m = 7`) to `F(m)`: 0.01–0.3 between neighbouring sectors (0.01 at the near tie of 0 vs 1), where `F` differs by more.
- Not computed here: the full training sets (`P = 11791, 12665`) and CIFAR-10.

## 9. Version `2026-12-01b`: the procedures of the December drafts, with a better search
What changed in the code:
- `log γ_n(Q) = log c_n + n/2 log Q − N1 Q/2` with `c_n = (N1/2)^(n/2)/Γ(n/2)` (S7, S9: "the normalization of `γ_{N−m}`, which
  depends on the sector"): `F(m)` changes by `log c_{N1−m}/c_{N1} ≈ −m(m+2)/(4 N1)` (−0.0008 for `m = 1`, −0.016 for `m = 7`).
- KR saddle solved to machine precision: `1/Q − (1 + M − s²) ~ 1e-16` (paper: `1e-13`).
- Bulk readouts, Eq. (4) / (S14)–(S15): `readouts-2fkr.npy`, `bulk` in every sector of the json, `gp.readout_spectrum()`.
  Band `m* ± 1` of Fig. 2: `trainLossBand-2fkr.npy`, `testLossBand-2fkr.npy`.
- New unit: besides the starts of the paper (annealed tilt, Hebbian direction at four norms, copies), 32 random
  directions at the prior scale without tilt (80 iterations each, the best 8 to the end) and 12 restarts
  around the best candidate (`w → 0.8 w + 0.6 |w| ξ`, kept when `J` increases).
- Every sector is built from two solutions of the previous one (the best and the next one within 30 nats of `F`),
  and from the *line of the paper*: the solution obtained from KR with the starts of the paper only, sector after
  sector (the search of the first version), continued with those starts when it is not among the best two. The
  three best starts of the paper are always relaxed jointly, besides the three best ones overall. A sector is
  therefore never below what the search of the paper finds in the same run.
- relu: a relaxation stops when it gains less than `1e-3` in 30 iterations.
- The version is saved with the points and with the checkpoints; those of another version are reported / ignored.
- Unchanged: the data loading, the closure (Eq. 5), the per-sector saddle, the counting, the predictor, `--thr`.

Why (4 vs 9 relu, `P = 2000`, paper subset; `J − E_0` of the one-unit solution, `E_0` = KR):
- the starts of the paper reach maxima at 51–61 (annealed tilt, Hebbian `×0.5, ×1`) and, depending on rounding, 56–99
  from the Hebbian direction `×2, ×4`: this was the difference between two runs of the same command (Sec. 8);
- a random start at the prior scale relaxes to the prior once in three and otherwise to a maximum between 48
  and 100; one in eight reaches 95 or more (120 starts);
- these are different maxima and not stalled relaxations (500 more iterations, also on a smoothed relu, gain
  less than 1): the unit is active on about 80% of one class and 15% of the other at the high ones, on all
  of one class and 26% of the other at the Hebbian ones, with cosines from −0.9 to 0.9 between them. The value
  of `J` orders the high ones as `F` does (`J − E_0 = 99, 88, 77` give `F = 15.7, 12.7, 7.2`);
- restarts around the best of 8 random starts reach 100.6–102.9 in 16 steps (five seeds): the high maxima are
  close to each other. With erf the random starts relax to the prior in about 25 evaluations.

Reproducibility, the same command twice (4 vs 9 relu, `P = 2000`, paper subset; Table S2: 0.1353 (3), `Q = 1.14`, HMC 0.1353):

| version | `F(1 … 5)` | `m*` | `Q` | test loss |
|---|---|---|---|---|
| first, run A | −1.2, 5.6, 5.2, −4.6 | 2 | 1.265 | 0.1390 |
| first, run B | 17.0, 27.6, 30.3, 15.4, 2.3 | 3 | 1.092 | 0.1332 |
| present, run A | 18.5, 28.1, 33.8, 21.9, 5.6 | 3 | 1.069 | 0.1348 |
| present, run B | 19.0, 29.0, 34.1, 21.9, 5.5 | 3 | 1.073 | 0.1351 |
| present, run C | 19.0, 29.5, 36.3, 22.7, 10.3 | 3 | 1.070 | 0.1342 |

(A and B were run before the line of the paper was added to the parents, C with the final code: the additional
candidates raise `F(3)` by 2 nats.)

The other points, present version (first version in brackets where different):

| case (paper subsets, all test images) | 2F-KR test (`m*`), `Q` | `F` |
|---|---|---|
| 4 vs 9 erf `P = 1000` | 0.1713 (1), 0.960 | 72.26, 45.52 |
| 4 vs 9 erf `P = 2000` | 0.1360 (1), 0.839 | 317.49 |
| 4 vs 9 erf `P = 4000` | 0.1045–0.1047 (1 and 2), 0.928 and 0.881 [0.1025 (2)] | 629.63, 628.85–629.10, 618.56–618.88 [623.99, 629.10, 618.56] |
| 0 vs 1 erf `P = 2000`, `4000` | 0.0248 (3), 0.680; 0.0148 (3), 0.502 | 8.27, 10.10, 10.60, 10.50, 8.84; 77.66, 95.49, 99.99, 98.39, 92.65 |
| 0 vs 1 relu `P = 1000`, `2000`, `4000` | = KR (0); = KR (0); 0.0177 (1), 0.558 | –; −3.75; 34.20 |
| 4 vs 9 relu `P = 500`, `1000` | = KR (0); = KR (0) | –; −5.7, −18.0 [−11.42, −25.17] |

| case (`data.py`, `main.py`) | 2F-KR test (`m*`), `Q` | first version | HMC |
|---|---|---|---|
| 4 vs 9 erf `P = 1000`, `Pt = 1000` | 0.1594 (1), 0.988; train 0.0500 | 0.1582 (1), 0.986 | 0.157; 0.0499 |
| 4 vs 9 erf `P = 2000` | 0.1179 (1), 0.853; train 0.0406 | the same | 0.1166; 0.0404 |
| 4 vs 9 erf `P = 4000` | 0.0997 (2), 0.906; train 0.0423 | 0.1015 (1), 0.972; train 0.0434 | 0.0936; 0.0404 |
| 0 vs 1 relu `N1 = P = 1000`, `s = 1, 4, 16, 64` | 0.0396 (0), 0.0185 (1), 0.0117 (1), 0.0089 (2) | the same | Table III of Sec. 5 |

- 4 vs 9 erf `P = 4000` (paper subset): a restart finds a one-unit solution 5.6 nats above the previous one, and the
  best two-unit solution comes from the *second* one-unit solution (from the first: `F(2) = 619.95`). `F(1) − F(2) = 0.5–0.8`
  in two runs, with a Monte Carlo error of 2: the two sectors are tied and the loss is their mixture, 0.1045–0.1047
  (sector 1: 0.1058, sector 2: 0.1025; Table S2: 0.1018 (2)).
- 4 vs 9 erf `P = 4000` (`data.py`): the second parent gives `F(2) = 591.25` against 571.94, above `F(1) = 585.28`: `m* = 2`
  and the loss moves toward HMC.
- 4 vs 9 erf `P = 1000` (`data.py`): the restart raises `F(1)` from 84.34 to 85.04, on a solution with a 0.8% larger
  test loss.
- 4 vs 9 relu `P = 4000` (paper subset): `F(1), F(2), F(3) = 94.6, 165.1, 226.7` against `62.6, 116.4, 228.1` of the first version
  (which then gave `220.1, 193.0`, `m* = 3`, 0.1049; Table S2: 0.1023 (4)). The third sector comes from the line of the
  paper: the two best two-unit solutions (`F = 165.1, 162.1`) give `F(3) = 207.8`, the two-unit solution of the line
  (`F = 137.6`) gives 226.7. Without the line the search was worse than the first version at this point
  (`F(3), F(4) = 210.8, 212.5`): a better solution with `m − 1` units is not a better start for `m` units.
- The largest `F` (the best variational bound) is what the search maximises: it is not the smallest test loss.

Cost on one core (the numbers of Sec. 7 are those of the first version): erf `P = 1000`, `2000`, `4000`: 30 s, 1 min, 4–18
min (1–5 sectors); relu `P = 1000`: 3 min, `P = 2000`: 22 min (5 sectors), `P = 4000`: 53 min for the first three sectors of 4 vs 9 (about 25 min for each of the next ones). Up to three parents
per sector make most of the cost: `--nParents 1` keeps the best one and the line of the paper;
`--nDirect 0 --nHop 0 --nParents 1` is the search of the first version (the starts of the paper, one parent).
Not run with this version: the full training sets, CIFAR-10, and 4 vs 9 relu `P = 4000` beyond its third sector.

## 10. Version `2026-12-01c`: backward moves (Fashion-MNIST 5 vs 9, erf, `N1 = 1000`, `T = 0.05`, `data.py`, `Pt = 1000`)
With the version `b` the theory followed HMC on Fashion-MNIST 1 vs 9 at every `P` and on 5 vs 9 at `P ≤ 1500` and at
`P = 6000`, and was far from it at `P = 2000, 3000, 4000` (`Q` above 1 where HMC has 0.5–0.7).

What happens. 5 vs 9 has a one-unit solution in which the unit is saturated and classifies the training set: at
`P = 2000`, `λ0|w|²/N0 = 0.59`, `sign(h)` equal to the label on 99.8% of the training points and 96.4% of the test
points, readout 23 prior standard deviations, `Q = 0.73`. It is the dominant sector (`J − E_0 = 380`, `F = 280`). All the
starts of a first unit (annealed, Hebbian, 32 random, restarts; also starts at a depleted `Q`) end instead on a
weak unit whose threshold falls inside one class (pre-activation `−4.61 ± 0.91` on the ankle boots, where the erf is
saturated at −1, and `−0.51 ± 0.84` on the sandals; the strong unit has `−2.34 ± 0.90` and `+1.98 ± 0.85`;
sign equal to the label on 65% of the points; `J − E_0 = 69`, `F = 18.5`, `Q = 1.16`): on the straight line between the two
solutions `J` goes 219 nats below the weak one (150 below KR). The strong unit is reached only when a second unit is searched
next to the weak one, and the joint relaxation then sends the weak unit back to the prior. The version `b`
discarded that configuration ("a unit is not condensed") and kept the weak sector 1 (in the log of that
version: `J = 1529.357, l0|w|^2/N0 = [0. 0.592]` against `J = 1218.319` of the sector 1).

The fix. Solutions with fewer units met while working on a sector — units back to the prior in a joint
relaxation, or the solution of a sector without one of its units — are evaluated, and replace the solution of
their own sector when `F` is larger by more than `backTol = 5` nats; the search then goes back to that sector.
(With 0.5 nats the moves were also taken among the nearly degenerate one-unit maxima of MNIST 4 vs 9, `F` within
1 nat of each other, below the Monte Carlo error: three moves at `P = 2000`, about three times the time, loss 0.1193
instead of 0.1179. With 5 nats that point is identical to the version `b`.)

| P | HMC: test / train / Q (units) | version `b`: test / train / Q (`m*`) | now: test / train / Q (`m*`) |
|---|---|---|---|
| 250 | 0.2375 / 0.0446 / 1.009 (0) | 0.2386 / 0.0449 / 1.010 (0) | the same |
| 500 | 0.2032 / 0.0467 / 1.030 (0.06) | 0.2058 / 0.0476 / 1.033 (0) | the same |
| 1000 | 0.1542 / 0.0396 / 0.895 (1.1) | 0.1557 / 0.0395 / 0.887 (1) | the same |
| 1500 | 0.1341 / 0.0336 / 0.785 (1.0) | 0.1358 / 0.0343 / 0.788 (1) | the same |
| 2000 | 0.1185 / 0.0318 / 0.731 (1.0) | 0.1388 / 0.0485 / 1.158 (1) | 0.1201 / 0.0321 / 0.726 (1) |
| 3000 | 0.1056 / 0.0271 / 0.603 (1.0) | 0.1188 / 0.0460 / 1.223 (1) | 0.1074 / 0.0279 / 0.609 (1) |
| 4000 | 0.0948 / 0.0262 / 0.543 (1.0) | 0.1059 / 0.0446 / 1.284 (1) | 0.0964 / 0.0267 / 0.546 (1) |
| 6000 | 0.0761 / 0.0249 / 0.466 (1.0) | 0.0783 / 0.0252 / 0.459 (1) | the same (run on the Mac) |
| 11000 | 0.0690 / 0.0488 / 0.925 (6.9) | 0.0690 / 0.0265 / 0.415 (2) | 0.0694 / 0.0266 / 0.423 (1), see below |

HMC: averages over the last 60 stints of `output.txt` of the runs in `hmc-runs`. Now: `F(1) = 279.8, 576.6, 846.3` at
`P = 2000, 3000, 4000` (version `b`: 18.5, 53.7, 103.8). The test loss is 1.3–1.7% above HMC, the train loss 1–3%, `Q`
within 1%.

`P = 11000`. On the solutions saved by the run of the version `b` (weak + strong unit, `F(2) = 2216.2`), the strong unit
alone has `F = 2258.4`; the run of the version `c` on the Mac (`th-runs`, all nine `P`) confirms it: a backward move,
`F = 2258.4, 2215.6, 2160.9`, `m* = 1`, `Q = 0.423`, train 0.0266, test 0.0694. There are two HMC runs at this `P`. The
one with warmup 1000 (93 stints) is in another state (about 7 units above threshold, `Q = 0.92`) and is not
stationary: its train loss is still going down, from 0.077 to 0.045. The one with warmup 2000 (19 stints) is flat
from its third stint at `Q = 0.397`, train 0.0240, test 0.0650, with 2.3 units above threshold: the theory is on that
branch, but +6.5% in `Q`, +11% in the train loss and +7% in the test loss, and it has one unit where HMC counts more
than two. Either the search misses a better two-unit solution or 19 stints are too few (open).
The runs on the Mac give, at `P = 4000`, `F(1) = 842.6` and a test loss 0.0950 (0.2% from HMC) instead of the 846.3 and
0.0964 of the table (test machine): the relaxations end on slightly different solutions on the two machines.
A note with figures on this case: `2fkr/Claude outputs/2fkr-fashion59-what-changed.pdf`.

Unchanged by the backward moves: Fashion-MNIST 1 vs 9 at `P = 1500, 2000, 3000, 4000` (same `F(m)`, `m* = 0, 2, 5, 4`),
MNIST 4 vs 9 erf at `P = 1000, 2000` and MNIST 0 vs 1 relu `s = 16` (Sec. 9). MNIST 4 vs 9 erf at `P = 4000`: one move,
`F(3)` from 583.6 to 590.0; `m* = 2` as before, loss 0.0982 instead of 0.0997 (HMC 0.0936) because the sector 3 now has
weight 0.22 in the mixture.
When the dominant sector is on another branch, the sectors `m* ± 1` of the band files can belong to the weak
branch (5 vs 9 at `P = 3000`: `F = 576.6, 49.1, 34.7`), so the band is not a small variation there.
