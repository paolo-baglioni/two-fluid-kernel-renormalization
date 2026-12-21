#!/bin/bash
#SBATCH --partition=gpu_fisstat
#SBATCH --qos=gpu_fisstat
#SBATCH --gres=gpu:l40s_fisstat:1
#SBATCH --mem=35G
#SBATCH --time=0-01:30:00
#SBATCH --job-name=fig3_gputest
#SBATCH --output=%x.o%j
# Gate for the production runs: the container sees the GPU, the sampler checks pass on it, and a short run gives
# the time per epoch.  Submit from hmc-data-averaged/:   sbatch jobs/gpu_test_parma.slurm
set -euo pipefail
module load apptainer/1.2.5
unset APPTAINER_BIND SINGULARITY_BIND
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
run="apptainer exec --nv --bind $(dirname $PWD) $PWD/container/fig3.sif python3 -u"
$run -c 'import jax; print("jax", jax.__version__, jax.devices("gpu"))'
$run tests/check_sampler_on_cluster.py
echo "--- timing: N0 = N = 500, P = 2000, 200 warmup + 200 sampling epochs"
cd ../hmc-code            # the sampler is started from its own folder
set +e
SECONDS=0
timeout 45m $run $SLURM_SUBMIT_DIR/run.py --task single_index --act erf --N0 500 --N1 500 --P 2000 --Pt 10000 --warmup 200 \
    --epochs 400 --savingStep 10 --bufferSize 10 --fresh --runsDir "$SLURM_SUBMIT_DIR/hmc-timing"
rc=$?
set -e
echo "timing run: exit $rc after $SECONDS s"
[ "$rc" -eq 0 ] || [ "$rc" -eq 124 ]      # running out of the 45 minutes does not block the production runs
