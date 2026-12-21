#!/bin/bash
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-00:45:00
#SBATCH --job-name=fig3_check
#SBATCH --output=%x.o%j
# Sampler checks on a CPU node, inside the container.  Submit from hmc-data-averaged/:
#     sbatch jobs/check_parma.slurm
set -euo pipefail
module load apptainer/1.2.5
unset APPTAINER_BIND SINGULARITY_BIND
cd "$SLURM_SUBMIT_DIR"
run="apptainer exec --env JAX_PLATFORMS=cpu --bind "$(dirname "$PWD")" container/fig3.sif python3 -u"
$run -c 'import jax, numpyro; print("jax", jax.__version__, "numpyro", numpyro.__version__, jax.devices())'
$run tests/test_sampler_formulas.py
$run tests/check_sampler_on_cluster.py
