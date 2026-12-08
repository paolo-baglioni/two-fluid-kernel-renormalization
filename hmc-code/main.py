"""
main.py -- NUTS sampling (numpyro) of the posterior of a Bayesian one-hidden-layer network.  Everything is
given on the command line; main.py creates the run folder ../hmc-runs/<name>/, writes parameters.json there
and appends the observables to it while it samples.  It prints to stdout only (redirect it with
"> <folder>/output.txt" in the sbatch script, as jobSetup.ipynb does):

    python main.py --task mnist --labels 4 9 --P 1000                     # MNIST 4 vs 9, erf, N1 = 1000, T = 0.05
    python main.py --task mnist --labels 0 1 --P 2000 --act relu
    python main.py --task fashion --labels 0 6 --P 1000                   # Fashion-MNIST T-shirt/top vs Shirt
    python main.py --task single_index --N0 40 --N1 500 --P 2000 --act erf       # Gaussian-input erf teacher
    python main.py --task mnist --labels 0 1 --P 1000 --act relu --s 16          # lambda1 = s, T = 0.05 / s (Fig. 3)
    python main.py --task cifar --labels 0 1 --N0 3072 --P 1000 --act relu --s 1000
    python main.py --task mnist --labels 4 9 --P 4000 --collapsed             # readouts integrated analytically
    python main.py --task mnist --labels 4 9 --P 4000 --saveCondensate        # also save n. of condensed units
    python main.py --task mnist --labels 4 9 --P 4000 --saveReadouts          # also save the readouts vbar (Fig. 1c)
    python main.py --task mnist --labels 4 9 --P 11000 --act relu --warmup 2000 \
        --initFrom ../hmc-runs/hmc-mnist49_relu_N0_784_N1_1000_L_1_l0_1.0_l1_1.0_P_6000_Pt_1000_wp_1000_T_0.05
                                                                              # start from the last weights of a P=6000 run

Model:  f(x) = N1^-1/2 sum_i v_i act(w_i . x / sqrt(N0)),  w_i ~ N(0, 1/l0), v_i ~ N(0, 1/l1), Gaussian likelihood
of variance T (deeper networks with --L).  Sampler: NUTS (numpyro) on all the weights, as hmc-nn-debug/main.py,
with step size and mass matrix adapted during the warmup.  --collapsed samples the hidden weights only, with
the readouts integrated out (observables.collapsed_loglik).  Single precision by default (--float64 for double).

Chain:  --warmup trajectories of warmup, then (epochs - warmup) // (savingStep * bufferSize) stints of
bufferSize saved samples each (one every savingStep trajectories); the outputs are appended after every stint,
so a run can be stopped at any time (the cluster walltime usually does).

Output in ../hmc-runs/<name>/ (NpyAppendArray files, one value per saved sample):
    parameters.json               the parameters used (= the command line)
    trainLoss.npy, testLoss.npy   MSE of the sampled network (full sampler) or of the exact conditional predictor
                                  E_v[(f - y)^2 | W] (--collapsed)
    Q.npy                         bulk renormalization  Q = l1 < vbar_i^2 + Cov_ii >  over the non-condensed units
                                  (readouts given W, observables.py; a unit is condensed if |vbar_i| sqrt(l1) > thr)
    nCondensed.npy                number of condensed units  (only with --saveCondensate)
    Qgap.npy                      Q_eff of the Letter: the same average over the units that are not GAPPED, i.e. not
                                  above thr AND separated by a gap from the rest (observables.gap_condensed: sorted
                                  |vbar_i| sqrt(l1), cut at the largest ratio between consecutive values among the units
                                  above thr, including the last one above against the first below)
    nGap.npy                      number of gapped units  (only with --saveCondensate)
    readoutMean.npy               (samples, N1) float32: conditional readout means vbar_i sqrt(l1) of every unit, in prior
                                  standard deviations, unsorted (only with --saveReadouts; 4 N1 bytes per saved sample)
    lastConfig.npz                the last saved configuration of the weights (w1, w_out)
    checkpoint.pkl                full sampler state after the last stint (weights, step size, mass matrix, stint)
Starting procedure (printed at the top of the output): if the folder already holds the train / test histories and
checkpoint.pkl, the run RESTARTS from the last configuration and sampler state and appends to the histories (the
same trajectories an uninterrupted run would produce; a larger --epochs extends a finished run).  Otherwise it
STARTS FROM SCRATCH.  --fresh forces a start from scratch.  Relaunching the same sbatch file is therefore all
that is needed after the walltime kills a job.
Initial configuration of a start from scratch: numpyro's default (every weight uniform in (-2, 2)), or, with
--initFrom <run folder>, the lastConfig.npz of another run with the same network (N0, N1, L, sampler) -- typically
the same task at a smaller P, whose weights are already close to the large-P posterior.  The warmup (step size and
mass matrix) then runs as usual from there, on the data of this run.  The run name gets "_init_P_<P of that run>",
so the run does not land in (and resume) the folder of a run started from the default.  On a restart --initFrom
is ignored: the chain continues from its own checkpoint.
Jobs for the cluster (sbatch files that call this command line) are created by jobSetup.ipynb.
"""
import argparse
import json
import os
import pickle
import shlex
import sys
import time

import numpy as np

from data import task_name

PARAMETER_KEYS = ["N0", "N1", "L", "l0", "l1", "P", "Pt", "T", "epochs", "warmup", "savingStep", "bufferSize",
                  "task", "act", "labels", "dataSeed", "teacherAct", "dataDir", "s", "collapsed",
                  "targetAccept", "seed", "initFrom", "float64", "thr", "saveCondensate", "saveReadouts", "tag",
                  "runsDir"]


# ------------------------------------------------------------------------------------------------------------
# command line, parameters, run name
# ------------------------------------------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("network")
    g.add_argument("--N0", type=int, default=28 * 28, help="input dimension (784 mnist, 3072 cifar colour, 40 single_index)")
    g.add_argument("--N1", type=int, default=1000, help="hidden units N")
    g.add_argument("--L", type=int, default=1, help="hidden layers")
    g.add_argument("--l0", type=float, default=1.0, help="lambda_0, prior precision of the hidden weights")
    g.add_argument("--l1", type=float, default=1.0, help="lambda_1, prior precision of the readouts")
    g.add_argument("--T", type=float, default=0.05, help="temperature (likelihood variance)")
    g.add_argument("--act", type=str, default="erf", choices=["erf", "relu", "tanh", "linear"])
    g.add_argument("--s", type=float, default=None, help="scan toward mean field: sets l1 = s and T = T / s")
    g = p.add_argument_group("data")
    g.add_argument("--task", type=str, default="mnist", choices=["mnist", "fashion", "cifar", "single_index", "linear", "synthetic_1hl"],
                   help="fashion = Fashion-MNIST (0 T-shirt/top, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal, 6 Shirt, 7 Sneaker, 8 Bag, 9 Ankle boot)")
    g.add_argument("--P", type=int, required=True, help="training examples")
    g.add_argument("--Pt", type=int, default=1000, help="test examples")
    g.add_argument("--labels", type=int, nargs=2, default=[4, 9], help="the two classes (smaller -> -1, larger -> +1)")
    g.add_argument("--dataSeed", type=int, default=1234, help="seed of the data subset / teacher (deepbays convention)")
    g.add_argument("--teacherAct", type=str, default=None, help="single_index teacher nonlinearity (default: --act)")
    g.add_argument("--dataDir", type=str, default="../data", help="MNIST / Fashion-MNIST / CIFAR-10 folder (torchvision layout); downloaded there if missing")
    g = p.add_argument_group("sampler (NUTS)")
    g.add_argument("--collapsed", action="store_true", help="integrate the readouts analytically, sample W only")
    g.add_argument("--targetAccept", type=float, default=0.8, help="target acceptance probability of the step-size adaptation")
    g.add_argument("--epochs", type=int, default=50_000_000, help="total trajectories (warmup included)")
    g.add_argument("--warmup", type=int, default=1000, help="warmup trajectories")
    g.add_argument("--savingStep", type=int, default=10, help="one sample saved every savingStep trajectories")
    g.add_argument("--bufferSize", type=int, default=100, help="saved samples per stint (outputs flushed after each)")
    g.add_argument("--seed", type=int, default=0, help="PRNG seed of the chain")
    g.add_argument("--initFrom", type=str, default=None, help="run folder whose lastConfig.npz is the initial configuration "
                   "of a start from scratch (same N0, N1, L and sampler; e.g. the same task at a smaller P). "
                   "Default: numpyro's uniform init in (-2, 2)")
    g.add_argument("--float64", action="store_true", help="double precision (jax_enable_x64); default: single precision")
    g.add_argument("--progress", action="store_true", help="numpyro progress bar")
    g = p.add_argument_group("observables")
    g.add_argument("--thr", type=float, default=3.0, help="condensed unit: |vbar_i| sqrt(l1) > thr (prior standard deviations)")
    g.add_argument("--saveCondensate", action="store_true", help="also save the number of condensed units per sample")
    g.add_argument("--saveReadouts", action="store_true", help="also save the conditional readout means vbar_i sqrt(l1) of all "
                   "the units per sample (readoutMean.npy, N1 floats per sample: the readout spectrum of Fig. 1c)")
    g = p.add_argument_group("run folder")
    g.add_argument("--runsDir", type=str, default="../hmc-runs")
    g.add_argument("--tag", type=str, default="hmc", help="prefix of the run name")
    g.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint and start from scratch "
                   "(by default a run restarts from the checkpoint found in its folder)")
    return p


def parameters(argv):
    """Command line (list, or one string without 'python main.py') -> dict of the parameters of the run."""
    if isinstance(argv, str):
        argv = shlex.split(argv)
    a = build_parser().parse_args(argv)
    prm = {k: getattr(a, k) for k in PARAMETER_KEYS}
    prm["labels"] = sorted(int(l) for l in a.labels)
    if a.s is not None:                                   # lambda_1 = s, T = T / s: the scan of Fig. 3
        prm["l1"] = float(a.s)
        prm["T"] = a.T / a.s
    if a.task == "single_index" and prm["teacherAct"] is None:
        prm["teacherAct"] = a.act
    prm["name"] = run_name(prm)
    prm["folder"] = os.path.join(a.runsDir, prm["name"])
    prm["command"] = "python3 main.py " + " ".join(shlex.quote(s) for s in argv)
    prm["fresh"], prm["progress"] = a.fresh, a.progress
    return prm


def has_checkpoint(folder):
    """True if the folder holds the loss histories and the checkpoint (last configuration + sampler state)."""
    return all(os.path.exists(os.path.join(folder, f)) for f in ("checkpoint.pkl", "trainLoss.npy", "testLoss.npy"))


def run_name(prm):
    tn = task_name(prm["task"], prm["labels"])
    name = (f"{prm['tag']}-{tn}_{prm['act']}_N0_{prm['N0']}_N1_{prm['N1']}_L_{prm['L']}_l0_{prm['l0']}_l1_{prm['l1']}"
            f"_P_{prm['P']}_Pt_{prm['Pt']}_wp_{prm['warmup']}_T_{prm['T']}")
    if prm["task"] == "single_index" and prm["teacherAct"] not in (None, prm["act"]):
        name += f"_teacher_{prm['teacherAct']}"
    if prm["s"] is not None:
        name += f"_s_{prm['s']:g}"
    if prm["collapsed"]:
        name += "_collapsed"
    if prm["float64"]:
        name += "_float64"
    if prm["seed"] != 0:
        name += f"_seed_{prm['seed']}"
    if prm.get("initFrom"):
        name += f"_init_P_{init_source_P(prm['initFrom'])}"
    return name


def init_source_P(initFrom):
    """P of the run --initFrom points to, read from its folder name (no file access: jobSetup.ipynb builds the
    names on a machine where the cluster folders do not exist)."""
    import re
    m = re.search(r"_P_(\d+)_", os.path.basename(os.path.normpath(initFrom)))
    if m is None:
        raise ValueError(f"--initFrom {initFrom}: not a run folder of main.py (no _P_<P>_ in its name)")
    return int(m.group(1))


# ------------------------------------------------------------------------------------------------------------
# the run
# ------------------------------------------------------------------------------------------------------------
def run(prm):
    import jax
    import jax.numpy as jnp
    import jax.random as random
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS
    from npy_append_array import NpyAppendArray
    import BNNclass
    import functions
    import observables as obs
    from data import make_data

    folder = prm["folder"]
    beginTime = time.time()
    jax.config.update("jax_enable_x64", bool(prm["float64"]))        # before any array is created
    device, _ = functions.setup_jax_device()
    print(f" device : {device}\n precision : {'float64 (jax_enable_x64)' if prm['float64'] else 'float32'}\n")
    for k, v in prm.items():
        print(f" {k}: {v}")
    print()

    N0, N1, L = prm["N0"], prm["N1"], prm["L"]
    l0, l1, T = prm["l0"], prm["l1"], prm["T"]
    P, Pt = prm["P"], prm["Pt"]
    act = prm["act"]
    collapsed = bool(prm["collapsed"])
    has_readout = not collapsed
    savingStep, bufferSize = prm["savingStep"], prm["bufferSize"]

    # DATA
    x, y, xt, yt = make_data(prm["task"], N0, N1, act, P, Pt, labels=prm["labels"], dataSeed=prm["dataSeed"],
                             dataDir=prm["dataDir"], teacherAct=prm["teacherAct"])
    x, y, xt, yt = (jnp.array(a, dtype=float) for a in (x, y, xt, yt))   # float32, or float64 with --float64
    print(f" x: {x.shape}, y: {y.shape} (mean {float(jnp.mean(y)):.3f}), xt: {xt.shape}")

    # MODEL
    features = obs.make_features(act, N0, N1, L)
    if collapsed:
        def model(X, Y):
            params = {"w1": numpyro.sample("w1", dist.Normal(0.0, jnp.sqrt(1 / l0)).expand([N0, N1]))}
            for i in range(1, L):
                params[f"w{i+1}"] = numpyro.sample(f"w{i+1}", dist.Normal(0.0, jnp.sqrt(1 / l1)).expand([N1, N1]))
            numpyro.factor("loglik", obs.collapsed_loglik(features(params, X), Y, l1, T))
        bnn = None
    else:
        bnn = BNNclass.BayesianNeuralNetwork(N1=N1, L=L, l0=l0, l1=l1, T=T, act=act)
        model = bnn.model

    kernel = NUTS(model, target_accept_prob=prm["targetAccept"])

    warmupEpochs = int(prm["warmup"])
    stintEpochs = int(bufferSize * savingStep)
    emptyings = int((prm["epochs"] - warmupEpochs) // stintEpochs)
    mcmc = MCMC(kernel, num_warmup=warmupEpochs, num_samples=stintEpochs, thinning=savingStep, progress_bar=prm["progress"])
    print(f" sampler : NUTS{' on the hidden weights only (readouts integrated analytically)' if collapsed else ' on all the weights'}")
    print(f" warmup epochs : {warmupEpochs}\n stints : {emptyings} of {stintEpochs} epochs ({bufferSize} saved samples each)\n")

    # OBSERVABLES AND OUTPUT
    readout_fn = jax.jit(obs.make_readout_observables(features, l1, T, prm["thr"], x, y, xt, yt))
    names = (["trainLoss", "testLoss", "Q", "Qgap"] + (["nCondensed", "nGap"] if prm["saveCondensate"] else [])
             + (["readoutMean"] if prm["saveReadouts"] else []))
    ckpt_path = os.path.join(folder, "checkpoint.pkl")
    ckpt = None
    if prm["resume"]:
        with open(ckpt_path, "rb") as f:
            ckpt = pickle.load(f)
        rowsCk = ckpt.get("rows")                      # rows of every output at the checkpoint (older checkpoints:
        for n in names:                                # all the outputs had nSaved rows)
            path = os.path.join(folder, n + ".npy")
            if not os.path.exists(path):
                continue
            arr = np.load(path)
            keep = rowsCk.get(n, 0) if rowsCk is not None else min(len(arr), ckpt["nSaved"])
            if len(arr) != keep:                       # drop rows written after the checkpoint (killed mid-stint)
                print(f" {n}.npy: {len(arr)} rows, keeping the {keep} of the checkpoint")
                np.save(path, np.ascontiguousarray(arr[:keep]))
        print(f" restarting from the checkpoint: stint {ckpt['stint']}, {ckpt['nSaved']} saved samples, "
              f"last configuration of {ckpt['time']}")
    out = {n: NpyAppendArray(os.path.join(folder, n + ".npy"), delete_if_exists=ckpt is None) for n in names}
    nSaved = ckpt["nSaved"] if ckpt else 0
    rows = {n: (len(np.load(os.path.join(folder, n + ".npy"), mmap_mode="r"))
                if ckpt is not None and os.path.exists(os.path.join(folder, n + ".npy")) else 0) for n in names}
    for n in names:                                    # an output added on a restart (e.g. Qgap, nGap, readoutMean of a
        if ckpt is not None and rows[n] < nSaved:      # run started with an older version) starts at this point
            print(f" {n}.npy: {rows[n]} rows against {nSaved} samples of the chain (output added on a restart): "
                  f"its rows are the LAST samples of the chain")

    def checkpoint(stint):
        """Last configuration (weights) and the full sampler state, written atomically after every stint."""
        state = jax.device_get(mcmc.last_state)
        np.savez(os.path.join(folder, "lastConfig.npz"), **{k: np.asarray(v) for k, v in state.z.items()})
        with open(ckpt_path + ".tmp", "wb") as f:
            pickle.dump(dict(stint=stint, nSaved=nSaved, rows=dict(rows), state=state,
                             time=time.strftime("%Y-%m-%d %H:%M:%S")), f)
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def save(samples, stint):
        nonlocal nSaved
        t0 = time.time()
        r = obs.map_over_samples(readout_fn, samples, L, has_readout)
        res = {k: r[k] for k in ("Q", "nCondensed", "Qgap", "nGap", "readoutMean")}
        if has_readout:
            res["trainLoss"] = BNNclass.computeMse(bnn, samples, x, y, 1)
            res["testLoss"] = BNNclass.computeMse(bnn, samples, xt, yt, 1)
        else:                                          # collapsed: the exact conditional losses are the losses
            res["trainLoss"], res["testLoss"] = r["trainLossExact"], r["testLossExact"]
        for n in names:
            out[n].append(np.ascontiguousarray(np.asarray(res[n], dtype=np.float32 if n == "readoutMean" else np.float64)))
            rows[n] += len(res[n])
        nSaved += len(res["Q"])
        checkpoint(stint)
        msg = (f" stint {stint:5d}: train {float(jnp.mean(res['trainLoss'])):.5f}  test {float(jnp.mean(res['testLoss'])):.5f}"
               f"  Q {float(jnp.mean(res['Q'])):.4f}  n_cond {float(jnp.mean(res['nCondensed'])):.2f}"
               f"  Qgap {float(jnp.mean(res['Qgap'])):.4f}  n_gap {float(jnp.mean(res['nGap'])):.2f}")
        print(msg + f"  [{time.time() - t0:.1f}s obs, {time.time() - beginTime:.0f}s total]", flush=True)

    # SAMPLING
    beforeMcTime = time.time()
    if ckpt is None:
        init = load_init(prm, jnp) if prm["initFrom"] else None
        mcmc.warmup(random.PRNGKey(prm["seed"]), x, y, collect_warmup=True, init_params=init)
        save(mcmc.get_samples(), 0)
        first = 1
    else:
        mcmc.post_warmup_state = jax.tree.map(jnp.asarray, ckpt["state"])
        first = ckpt["stint"] + 1
    for stint in range(first, emptyings + 1):
        mcmc.run(random.PRNGKey(prm["seed"] * 100003 + stint), x, y)
        mcmc.post_warmup_state = mcmc.last_state
        save(mcmc.get_samples(), stint)
    for f in out.values():
        f.close()
    endTime = time.time()
    print(f" overhead time : {beforeMcTime - beginTime:.1f}\n mc time : {endTime - beforeMcTime:.1f}")


def load_init(prm, jnp):
    """Initial weights from <initFrom>/lastConfig.npz, checked against this run: same network (N0, N1, L), same
    sampler (the readouts w_out are sampled only without --collapsed), and, if its parameters.json is there, the
    same task / labels / activation."""
    src = prm["initFrom"]
    path = os.path.join(src, "lastConfig.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"--initFrom: {path} not found")
    pjson = os.path.join(src, "parameters.json")
    if os.path.exists(pjson):
        with open(pjson) as f:
            old = json.load(f)
        for k in ("task", "labels", "act", "N0", "N1", "L", "collapsed"):
            if k in old and old[k] != prm[k]:
                raise ValueError(f"--initFrom: {k} = {old[k]!r} in {src}, {prm[k]!r} in this run")
    N0, N1, L = prm["N0"], prm["N1"], prm["L"]
    shapes = {"w1": (N0, N1), **{f"w{i+1}": (N1, N1) for i in range(1, L)}}
    if not prm["collapsed"]:
        shapes["w_out"] = (N1, 1)
    cfg = np.load(path)
    missing = [k for k in shapes if k not in cfg.files]
    if missing:
        raise ValueError(f"--initFrom: {path} has no {missing} (keys {cfg.files})")
    for k, s in shapes.items():
        if cfg[k].shape != s:
            raise ValueError(f"--initFrom: {k} has shape {cfg[k].shape} in {path}, {s} in this run")
    init = {k: jnp.asarray(cfg[k], dtype=float) for k in shapes}   # float32, or float64 with --float64
    w1 = np.asarray(cfg["w1"], dtype=np.float64)
    print(f" initial configuration : {path} (P = {init_source_P(src)}; hidden units |w|^2/N0: median "
          f"{np.median(np.sum(w1 ** 2, 0)) / N0:.3f})\n", flush=True)
    return init


# ------------------------------------------------------------------------------------------------------------
def main():
    prm = parameters(sys.argv[1:])
    folder = prm["folder"]
    pjson = os.path.join(folder, "parameters.json")
    exists, complete = os.path.isdir(folder), has_checkpoint(folder)
    prm["resume"] = complete and not prm["fresh"]
    if prm["resume"]:                                   # histories + checkpoint found: continue the chain
        with open(pjson) as f:
            old = json.load(f)
        old.setdefault("restarted", []).append(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), epochs=prm["epochs"],
                                                   command=prm["command"]))
        old["epochs"] = prm["epochs"]
        with open(pjson, "w") as f:
            json.dump(old, f, indent=4)
        reason = "RESTART from the checkpoint found in the folder (train/test histories + last configuration + sampler state)"
    else:                                               # nothing (usable) in the folder: start from scratch
        os.makedirs(folder, exist_ok=True)
        prm["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(pjson, "w") as f:
            json.dump(prm, f, indent=4)
        if not exists:
            reason = "START FROM SCRATCH (new folder)"
        elif complete:
            reason = "START FROM SCRATCH (--fresh: the checkpoint in the folder is ignored and overwritten)"
        else:
            reason = "START FROM SCRATCH (folder exists but has no complete checkpoint: no histories / last configuration)"
    print(f"\n run folder : {folder}\n starting procedure : {reason}\n", flush=True)
    run(prm)


if __name__ == "__main__":
    main()
