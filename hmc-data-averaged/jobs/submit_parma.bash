#!/bin/bash
# Parma cluster: queue the GPU test and, behind it, every production run (they start only if the test succeeds;
# SLURM removes them if it fails).  N0 = 250 runs are queued first.  From hmc-data-averaged/, after the image has
# been built:   bash jobs/submit_parma.bash [options of make_jobs.py]
set -euo pipefail
cd "$(dirname "$0")/.."
set +u; module load apptainer/1.2.5; set -u
unset APPTAINER_BIND SINGULARITY_BIND
if squeue -u "$USER" -h -o %j | grep -q '^fig3_\(gputest\|[abcf]_\)'; then
    echo "Figure 3 runs are already queued or running (squeue -u $USER); nothing submitted" >&2
    exit 1
fi
rm -rf jobs/sbatch
apptainer exec --bind "$(dirname "$PWD")" "$PWD/container/fig3.sif" python3 -B jobs/make_jobs.py \
    --apptainer container/fig3.sif --module apptainer/1.2.5 "$@"
test=$(sbatch --parsable jobs/gpu_test_parma.slurm | tail -1)
echo "$test gpu_test" > jobs/submitted_ids.txt
for s in $(ls jobs/sbatch/*.bash | grep -v submit_all | awk '{print ($0 ~ /_N250_/ ? 0 : 1), $0}' | sort -k1,1n -s | cut -d' ' -f2); do
    id=$(sbatch --parsable --dependency=afterok:$test --kill-on-invalid-dep=yes "$s" | tail -1)
    echo "$id $(basename "$s" .bash)" >> jobs/submitted_ids.txt
done
echo "GPU test $test, $(($(wc -l < jobs/submitted_ids.txt) - 1)) production runs behind it (jobs/submitted_ids.txt)"
