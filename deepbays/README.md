# deepbays

The `deepbays` package implements the kernel theories and finite-network sampling used in
the EWA manuscript. It includes the Equivalent Wishart Ansatz and large-width
baselines for fully connected and convolutional Bayesian networks, with scalar
or multiple outputs. Supported tasks include square-loss regression and
cross-entropy classification (with a Laplace approximation).

This package is derived from the [Github repository](https://github.com/rpacelli/deepbays).

## Main workflow

Use the model classes in `deepbays.rkgp`:

1. Construct a model with the architecture, width, temperature and weight priors,
   then prepare its training data with `preprocess`.
2. Select the large-width baseline with `setIW`, or minimize the finite-width
   effective action using the model's optimization method.
3. Evaluate predictions with `predict`.

The figure scripts provide examples for each model and task.

## Package structure

- `rkgp`: effective actions, kernel renormalization and posterior predictions.
- `kernels` and `conv_geometry`: kernel maps and convolutional patch geometry.
- `NN`: finite networks, Langevin training and evaluation utilities.
- `sampling`: Pyro based posterior sampling, storage and diagnostics via arviz.
- `tasks`: dataset and synthetic-data helpers.

## Installation
Pip-install this local version inside the `ewa` environment, as described in the [main README](../README.md). 
