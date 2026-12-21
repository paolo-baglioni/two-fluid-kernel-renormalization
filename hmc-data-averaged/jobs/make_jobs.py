#!/usr/bin/env python3
"""
make_jobs.py -- writes one SLURM script per HMC run of Figure 3 into jobs/sbatch/, plus submit_all.bash.

    python jobs/make_jobs.py                                   # venv built from requirements/ (see README)
    python jobs/make_jobs.py --apptainer container/fig3.sif    # run inside the container instead
    python jobs/make_jobs.py --panels a b --seeds 0 1
    python jobs/make_jobs.py --panels a --cpu                   # CPU nodes (for the small runs)

Run it with the HMC environment's python (it asks run.py for the run names).  The runs go to
hmc-data-averaged/hmc-runs/<name>/.  A job killed by the walltime continues where it stopped when its script is submitted again.
"""
import argparse
import os
import shlex
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HMC = os.path.join(os.path.dirname(REPO), "hmc-code")
sys.path[:0] = [REPO, HMC]
import run  # noqa: E402  (the HMC entry point: single source of the run names)

# Parma cluster settings (from the sampler's jobSetup.ipynb)
SLURM = dict(partition="gpu_fisstat", qos="gpu_fisstat", gres="gpu:l40s_fisstat:1", mem="35G", time="0-24:00:00")
SLURM_CPU = {"partition": "cpu", "qos": "cpu", "cpus-per-task": 8, "mem": "16G", "time": "1-00:00:00"}

# Figure 3: loads alpha = P / N0, sizes N = N0
PANELS = {
    "a": dict(task="single_index", act="relu", sizes=[250, 500], alphas=[0.5, 1.5, 2.0, 2.1, 2.5, 3.0, 4.0]),
    "b": dict(task="single_index", act="erf", sizes=[250, 500], alphas=[2.0, 3.0, 3.5, 4.0, 5.0, 6.0]),
    "c": dict(task="two_index", act="erf", gamma=0.5, sizes=[250], alphas=[3, 4, 5, 6, 8, 10, 12, 14]),
    "f": dict(task="two_index", act="erf", gamma=1.0, sizes=[250], alphas=[4, 4.6, 4.8, 5, 5.5, 6, 8, 10]),
    # finite-size test of history iii (gamma = 0.5, alpha = 10, just below the 1 -> 2 units transition)
    "c1000": dict(task="two_index", act="erf", gamma=0.5, sizes=[1000], alphas=[10]),
}
RUN = dict(T=0.05, l0=1.0, l1=1.0, Pt=10000, warmup=1000, epochs=21000, savingStep=10, bufferSize=20)


def commands(panels, seeds, dataSeed, collapsed):
    """(stem, sampler options) of every run."""
    for key in panels:
        p = PANELS[key]
        for n in p["sizes"]:
            for alpha in p["alphas"]:
                for seed in seeds:
                    opts = dict(task=p["task"], act=p["act"], N0=n, N1=n, P=int(round(alpha * n)), seed=seed,
                                dataSeed=dataSeed, **RUN)
                    if p["task"] == "two_index":
                        opts["gamma"] = p["gamma"]
                    words = [w for k, v in opts.items() for w in (f"--{k}", str(v))]
                    words += ["--keepConfigs", "--runsDir",
                              os.path.join(REPO, "hmc-runs")]
                    if collapsed:
                        words.append("--collapsed")
                    stem = f"{key}_N{n}_P{opts['P']}_seed{seed}" + ("" if dataSeed == 1234 else f"_data{dataSeed}")
                    stem += "_collapsed" if collapsed else ""
                    yield stem, words


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panels", nargs="+", default=list(PANELS), choices=list(PANELS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="chain seeds")
    ap.add_argument("--dataSeed", type=int, default=1234)
    ap.add_argument("--collapsed", action="store_true", help="sampler option: readouts integrated analytically")
    ap.add_argument("--venv", default=os.path.join(REPO, ".venv-hmc"), help="virtual environment on the cluster")
    ap.add_argument("--apptainer", default=None, help="container image; used instead of --venv")
    ap.add_argument("--module", default=None, help="module to load first (not needed: the CUDA libraries are pinned wheels)")
    ap.add_argument("--cpu", action="store_true", help="CPU nodes instead of GPUs (settings SLURM_CPU)")
    for k, v in SLURM.items():
        ap.add_argument(f"--{k}", default=v)
    a = ap.parse_args()

    out = os.path.join(REPO, "jobs", "sbatch")
    report = os.path.join(REPO, "jobs", "report")
    os.makedirs(out, exist_ok=True)
    os.makedirs(report, exist_ok=True)
    if a.apptainer:
        python = f"apptainer exec {'' if a.cpu else '--nv '}--bind {shlex.quote(os.path.dirname(REPO))} {shlex.quote(os.path.abspath(a.apptainer))} python3"
    else:
        python = shlex.quote(os.path.join(os.path.abspath(a.venv), "bin", "python"))

    scripts = []
    for stem, words in commands(a.panels, a.seeds, a.dataSeed, a.collapsed):
        args = " ".join(shlex.quote(w) for w in words)
        folder = run.parameters(words)["folder"]   # the log is written inside it
        path = os.path.join(out, stem + ".bash")
        with open(path, "w") as f:
            f.write("#!/bin/bash\n")
            slurm = SLURM_CPU if a.cpu else {k: getattr(a, k) for k in SLURM}
            for k, v in slurm.items():
                f.write(f"#SBATCH --{k}={v}\n")
            f.write(f"#SBATCH --job-name=fig3_{stem}\n#SBATCH --output={report}/%x.o%j\n\n")
            f.write("set -euo pipefail\n")
            if a.module:
                f.write(f"module load {a.module}\n")
            if a.apptainer:                                # some modules bind node-local paths into every container
                f.write("unset APPTAINER_BIND SINGULARITY_BIND\n")
            f.write(f"cd {shlex.quote(HMC)}\n")
            f.write(f"mkdir -p {shlex.quote(folder)}\n")
            # the sampler falls back to the CPU without complaint when it finds no GPU: stop the job instead
            if not a.cpu:
                f.write(f"{python} -c 'import jax; print(jax.devices(\"gpu\"))'\n")
            f.write(f"{python} -u {shlex.quote(os.path.join(REPO, 'run.py'))} {args} >> {shlex.quote(os.path.join(folder, 'output.txt'))} 2>&1\n")
        scripts.append(path)
    with open(os.path.join(out, "submit_all.bash"), "w") as f:
        f.write("#!/bin/bash\n" + "".join(f"sbatch {shlex.quote(s)}\n" for s in scripts))
    print(f"{len(scripts)} scripts in {out}\nsubmit with:  bash {os.path.join(out, 'submit_all.bash')}")


if __name__ == "__main__":
    main()
