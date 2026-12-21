#!/bin/bash
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=0-01:00:00
#SBATCH --job-name=fig3_build
#SBATCH --output=%x.o%j
# Builds container/fig3.sif on the Parma cluster (CentOS 7 hosts, no root).  Submit from hmc-data-averaged/:
#     sbatch container/build_parma.slurm
set -euo pipefail
module load apptainer/1.2.5
mkdir -p "/node/$USER"
cd "$SLURM_SUBMIT_DIR"
export APPTAINER_CACHEDIR="$SLURM_SUBMIT_DIR/.apptainer-cache"
# On the compute nodes the module binds the node-local /node into every container; the base image has no such
# directory and the build stops there.  /node is also the large local disk to unpack on.
unset APPTAINER_BIND SINGULARITY_BIND
export APPTAINER_TMPDIR="$(mktemp -d "/node/$USER/fig3-build.XXXXXX")"
trap 'chmod -R u+w "$APPTAINER_TMPDIR" 2>/dev/null; rm -rf "$APPTAINER_TMPDIR"' EXIT
df -h /node | tail -1
apptainer --version
apptainer build --force container/fig3.sif container/fig3.def
ls -l container/fig3.sif
sha256sum container/fig3.sif
