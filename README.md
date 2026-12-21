# Two-Fluid Kernel Renormalization

Code and data of *Two-Fluid Kernel Renormalization: Condensation of Hidden Units in Bayesian Neural Networks*
(manuscript and Supplemental Material).

```
two-fluid-kernel-renormalization/
├── hmc-code/                  HMC (NUTS) sampling of the one-hidden-layer Bayesian network
├── th-code/                   theory at fixed data: infinite width, KR and 2F-KR
├── figures/real-data/         scripts and analysed data that redraw Fig. 1, Fig. 2 and Fig. S1
├── hmc-data-averaged/         HMC runs with Gaussian inputs and a teacher (Fig. 3 and Fig. S2)
├── th-data-averaged/          replica theory of the data-averaged case
├── figures/data-averaged/     scripts and analysed data that redraw Fig. 3 and Fig. S2
├── deepbays/                  the deepbays package (used only by the task `synthetic_1hl`)
├── condensate-env.yml         the conda environment
└── README-data-averaged.md    guide to the three data-averaged folders
```

Every folder has its own `README.md` with the options, the output files and the procedure. This file covers the
installation and gives an overview of the real-data part. The data-averaged part is described in
`README-data-averaged.md`.

## Installation
```
git clone https://github.com/paolo-baglioni/two-fluid-kernel-renormalization.git
cd two-fluid-kernel-renormalization
conda env create -f condensate-env.yml       # Python 3.13, numpy, scipy, matplotlib, jax, numpyro, torch, torchvision
conda activate condensate-env
pip install -e ./deepbays                    # needed only for the task synthetic_1hl
```
This is enough on a CPU. For HMC on a GPU, add the CUDA build of jax to the same environment:
```
pip install "jax[cuda12]==0.10.1"
```
All the commands below, and those of the other READMEs, assume `conda activate condensate-env`.

## Real data: sampling and theory
`hmc-code` and `th-code` are two independent programs with the same working scheme. One command line is one
run. `main.py` creates a run folder named after the parameters, saves `parameters.json` and the results there,
and continues from where it stopped when the same command is given again. Both read the datasets from `../data`
(torchvision layout, downloaded at the first use) through the same `data.py`, so the theory and the sampler
use the same examples, the same normalization and the same ±1 labels.

```
cd hmc-code && python main.py --task mnist --labels 4 9 --P 1000                 # sample one network
cd ../th-code && python main.py --task mnist --labels 4 9 --N1 1000 --P 1000     # predict the same point
```
The run names of the two programs share the same stem
(`<task><labels>_<act>_N0_…_N1_…_L_1_l0_…_l1_…_P_…_Pt_…_T_…`), so a theory run and the HMC runs it predicts can
be matched by name.

### `hmc-code/`: the simulations
Samples the posterior of the one-hidden-layer network on a two-class task with NUTS (NumPyro on JAX), either
on all the weights or, with `--collapsed`, on the hidden weights only with the readouts integrated out. Every
saved sample gives the train loss, the test loss, the bulk renormalization and the number of condensed units.
The results are written in `../hmc-runs/<name>/`.

The condensed units are identified in every sample by a gap in the sorted conditional readout means, as
described in Sec. S1 of the Supplemental Material: the ratios between consecutive sorted readouts are computed
among the largest ones, and if the largest ratio is at least 1.55 the units above it are condensed. A purely
Gaussian bulk of 1000 units is flagged in about 0.1% of the samples.

Details: `hmc-code/README.md`.

### `th-code/`: the theory
Computes, for a list of couples `(N1, P)`, the predictions of infinite width, of kernel renormalization (KR) and
of two-fluid kernel renormalization (2F-KR): a KR bulk plus `m` condensed units, with the occupation `m*` chosen
from the free energies `F(m)` of the sectors. Every sector is obtained with the Gaussian closure of Sec. S3 of
the Supplemental Material, on the full eigendecomposition of the `P × P` NNGP kernel. It runs on CPU. All the
2F-KR observables that are saved (train and test loss, `Q`, readouts) are those of the sector `m*` alone. The
results are written in `../th-runs/<name>/`.

Details: `th-code/README.md`. The initial conditions and the optimization that give the condensed directions
are described in `th-code/2fkr-closure-search.md`.

### `figures/real-data/`: the figures
`fig1.py`, `fig2.py` and `figS1.py` redraw Fig. 1, Fig. 2 and Fig. S1 from the analysed HMC results and the
theory curves stored in the same folder. No simulation and no theory run is needed:
```
cd figures/real-data
python3 fig2.py              # writes fig2.pdf next to the script
```
Details: `figures/real-data/README.md`.
