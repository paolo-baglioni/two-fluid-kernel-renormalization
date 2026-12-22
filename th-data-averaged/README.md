# Theory for the data-averaged figures (Fig. 3 and Fig. S2)

Replica theory of the one-hidden-layer Bayesian network with Gaussian inputs and a single-index or two-index teacher,
written from scratch from the theory (not taken from the paper's code, independent of `../th-code/`).

| file | content |
|---|---|
| `replica.py` | the free entropy of the sectors with `m = 0, 1, 2` condensed units, its saddle point, test loss, readouts and cosines |
| `run_fig3.py` | follows every branch in the load `alpha` down to its spinodal and finds the transitions; writes `../figures/data-averaged/th-results/<case>.json` |
| `test_theory.py` | checks of the formulas against numerical references |
| `DERIVATION.md` | the derivation |

The scripts need numpy, scipy and numba (`condensate-env`, or the pinned `../hmc-data-averaged/requirements/theory.lock`
with `bash ../hmc-data-averaged/setup_env.sh theory`).  Run from `th-data-averaged/`:

```bash
python test_theory.py
```

```bash
python run_fig3.py relu erf two0.5 two1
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

