"""
main.py -- two-fluid kernel renormalization (2F-KR) prediction for a Bayesian one-hidden-layer network, on a list
of points (N1, P).  Same scheme as ../hmc-code/main.py: everything is given on the command line, main.py creates
the run folder ../th-runs/<name>/, writes parameters.json there and saves the results of every point as soon as
it is computed.  It prints a few lines per point and writes the full log in the folder (see "Messages" below).

    python main.py --task mnist --labels 4 9 --N1 1000 --P 500 1000 2000 4000          # N fixed, P changes
    python main.py --task mnist --labels 0 1 --N1 250 500 1000 2000 --P 1000           # P fixed, N changes
    python main.py --task mnist --labels 4 9 --N1 500 1000 2000 --P 1000 2000 4000     # alpha = P / N1 = 2 fixed
    python main.py --task mnist --labels 0 1 --N1 1000 --P 1000 --act relu --s 16      # lambda1 = s, T = 0.05 / s
    python main.py --task cifar --labels 0 1 --N0 3072 --N1 1000 --P 1000 2000 --act relu
    python main.py --task single_index --N0 40 --N1 500 --P 500 1000 2000 --closure clip rk

Points:  --N1 a1 a2 a3 ... and --P b1 b2 b3 ... give the couples (a1, b1), (a2, b2), (a3, b3), ...  (a single value
of N1 or of P is repeated for all the couples).  The name of the run starts with what is kept fixed:
    alphaFix-...   P / N1 is the same for all the couples (N1 and P both change);   x axis of the outputs: N1
    NFix-...       N1 is fixed, P changes (also a single couple);                    x axis: P
    PFix-...       P is fixed, N1 changes;                                           x axis: N1
    NPlist-...     nothing is fixed (the two lists are written in the name);         x axis: P
The rest of the name is the one of the HMC runs (<task><labels>_<act>_N0_.._L_1_l0_.._l1_.._Pt_.._T_..), followed by
what changes the result when it is not the default: _s_.., _closure_rk or _closure_clip-rk, _thr_.., _dataSeed_..,
_seed_...  The other options (maxM, patience, nSamples, nJoint, nParents, nRandom, nDirect, nHop) and the version of
theory_2FKR.py are saved with every point, and a note is printed when a point found in the folder was computed
with different ones.

Model:  f(x) = N1^-1/2 sum_i v_i act(w_i . x / sqrt(N0)),  w_i ~ N(0, 1/l0), v_i ~ N(0, 1/l1), Gaussian likelihood of
variance T.  Theory: theory_2FKR.py (KR bulk + m condensed units, occupation m* from the sector free energies F(m)),
after the Letter and the Supplemental Material of 2026-12-01 (fixed data).
The data are loaded by data.py exactly as in hmc-code (same subsets, normalization and labels).

Every run computes three predictions at the same points and saves them in different files: infinite width (iw),
kernel renormalization (kr) and two-fluid kernel renormalization (2fkr).  --maxM 0 computes iw and kr only (the
2fkr files then repeat kr; the same command without --maxM 0 later adds the 2F-KR to those points).

Output in ../th-runs/<name>/  (arrays with one column per point, ordered along the x axis; rows as in the kr / iw
files of deepbays scripts, plus N1 and P):
    parameters.json                         the parameters (= the command line) and the list of the points
    trainLoss-iw.npy,   testLoss-iw.npy     infinite width (NNGP kernel K / l1, i.e. Q = 1; it does not depend on N1):
                                                                              rows [x, mse, bias, variance, N1, P]
    trainLoss-kr.npy,   testLoss-kr.npy     KR (sector m = 0):                rows [x, mse, bias, variance, N1, P]
    orderParams-kr.npy                      KR order parameter:               rows [x, Q_KR, N1, P]
    trainLoss-2fkr.npy, testLoss-2fkr.npy   2F-KR (clipped-curvature closure): rows [x, mse, bias, variance, N1, P]
                                            mse = bias + variance of the Bayesian predictor, sectors weighted e^F(m)
    trainLossBand-2fkr.npy, testLossBand-2fkr.npy   the sectors m* - 1, m*, m* + 1 (the band of Fig. 2 of the Letter):
                                            rows [x, mse(m* - 1), mse(m*), mse(m* + 1), N1, P], nan where there is no sector
    orderParams-2fkr.npy                    rows [x, Q_KR, Q_2FKR (sector m*), m*, N1, P, F(m*), number of sectors]
    readouts-2fkr.npy                       bulk readouts (Eq. 4 of the Letter), in prior standard deviations: rows
                                            [x, sigma_v KR, sigma_v 2F-KR (sector m*), 1/(1+M) KR, 1/(1+M) 2F-KR, N1, P,
                                             largest and smallest condensed readout |u_a| of the sector m* (nan if m* = 0)]
    sectors-2fkr.json                       for every point: F(m), Q_m, losses, readouts ... of every sector
    *-2fkr-rk.*                             the same for the (rho, kappa) closure (--closure rk, or clip rk for both)
    points/N1_<N1>_P_<P>.json, .npz         everything about one point (.npz: directions W0 of every sector)
Messages.  The terminal gets a few lines per point: in blue the line that opens a point (N1, P), in red the line
that closes it (finished, with the time, or FAILED, with the error: the run then goes on with the next point) and
the last line of the run, in yellow the results of the point and what needs attention (notes on the points found
in the folder, a search that goes back to a previous sector).  Everything, including every step of the search of
every sector, is written without colours in the run folder:
    output.txt                              the whole run (appended at every command); also the table of --collect
    output_N1_<N1>_P_<P>.txt                the same for a command with --point i (the parallel tasks of an sbatch
                                            script would otherwise write the same file together)
    --log NAME                              another name (two runs at work in the same folder at the same time)
--quiet: only the lines that open and close a point and its results; --verbose: everything on the terminal too;
--color auto | always | never (auto: colours only when the output is a terminal).

Starting procedure (printed at the top of the output): the points already in the folder are not recomputed
(--fresh recomputes them; a point saved without the infinite-width prediction gets it added, the rest is kept),
and a point that was interrupted restarts from the last sector it had found
(points/..._partial.npz), so a run killed by the walltime is completed by submitting the same command again; a
run can also be extended with new points.  --point i computes only the i-th couple (used by the sbatch scripts to
run the points in parallel), --collect only rebuilds the arrays from the points found in the folder.
Jobs for the cluster (CPU partition) are created by jobSetup.ipynb.
"""
import argparse
import json
import os
import shlex
import sys
import time


def _set_threads(argv):
    """Number of threads (BLAS / torch): --threads, else SLURM_CPUS_PER_TASK.  Set before numpy / torch are imported."""
    n = None
    if "--threads" in argv:
        n = argv[argv.index("--threads") + 1]
    elif os.environ.get("SLURM_CPUS_PER_TASK"):
        n = os.environ["SLURM_CPUS_PER_TASK"]
    if n is not None:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[var] = str(int(n))
    return None if n is None else int(n)


_THREADS = _set_threads(sys.argv)

import numpy as np

from data import task_name

PARAMETER_KEYS = ["N0", "N1", "L", "l0", "l1", "P", "Pt", "T", "task", "act", "labels", "dataSeed", "teacherAct", "dataDir",
                  "s", "closure", "maxM", "patience", "nSamples", "nJoint", "nParents", "nRandom", "nDirect", "nHop", "thr", "rkRefine", "seed",
                  "tag", "runsDir"]
SUFFIX = {"clip": "2fkr", "rk": "2fkr-rk"}                      # file names of the two closures
VERSION = "2026-12-01c"                                         # = theory_2FKR.VERSION (checked in run())
SETTINGS = ["closure", "maxM", "patience", "nSamples", "nJoint", "nParents", "nRandom", "nDirect", "nHop", "thr", "rkRefine", "seed"]   # saved with a point


# ------------------------------------------------------------------------------------------------------------
# command line, parameters, run name
# ------------------------------------------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("network")
    g.add_argument("--N0", type=int, default=28 * 28, help="input dimension (784 mnist, 3072 cifar colour, 40 single_index)")
    g.add_argument("--N1", type=int, nargs="+", default=[1000], help="hidden units N: one value per point (or a single value)")
    g.add_argument("--l0", type=float, default=1.0, help="lambda_0, prior precision of the hidden weights")
    g.add_argument("--l1", type=float, default=1.0, help="lambda_1, prior precision of the readouts")
    g.add_argument("--T", type=float, default=0.05, help="temperature (likelihood variance)")
    g.add_argument("--act", type=str, default="erf", choices=["erf", "relu"])
    g.add_argument("--s", type=float, default=None, help="scan toward mean field: sets l1 = s and T = T / s")
    g = p.add_argument_group("data")
    g.add_argument("--task", type=str, default="mnist", choices=["mnist", "fashion", "cifar", "single_index", "linear", "synthetic_1hl"],
                   help="fashion = Fashion-MNIST (0 T-shirt/top, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal, 6 Shirt, 7 Sneaker, 8 Bag, 9 Ankle boot)")
    g.add_argument("--P", type=int, nargs="+", required=True, help="training examples: one value per point (or a single value)")
    g.add_argument("--Pt", type=int, default=1000, help="test examples")
    g.add_argument("--labels", type=int, nargs=2, default=[4, 9], help="the two classes (smaller -> -1, larger -> +1)")
    g.add_argument("--dataSeed", type=int, default=1234, help="seed of the data subset / teacher (deepbays convention)")
    g.add_argument("--teacherAct", type=str, default=None, help="single_index teacher nonlinearity (default: --act)")
    g.add_argument("--dataDir", type=str, default="../data", help="MNIST / Fashion-MNIST / CIFAR-10 folder (torchvision layout); downloaded there if missing")
    g = p.add_argument_group("theory (2F-KR)")
    g.add_argument("--closure", type=str, nargs="+", default=["clip"], choices=["clip", "rk"],
                   help="Gaussian closure of the condensed sector: clip = clipped curvature (no free parameter), "
                        "rk = (rho, kappa) ansatz; 'clip rk' computes both on the same directions (the first one drives the search)")
    g.add_argument("--maxM", type=int, default=12, help="largest number of condensed units explored")
    g.add_argument("--patience", type=int, default=2, help="stop after this many sectors in a row with F(m) below the best one")
    g.add_argument("--nSamples", type=int, default=96, help="samples of the condensed weights (Monte Carlo average of the reward and of the predictor)")
    g.add_argument("--nJoint", type=int, default=3, help="starts of a new unit that are relaxed jointly with the other units (the largest F is kept)")
    g.add_argument("--nParents", type=int, default=2, help="solutions of the sector m - 1 from which the sector m is built (the best one "
                                                           "and those within 30 nats of it), besides the line of the starts of the paper; "
                                                           "1: the best one only, less time")
    g.add_argument("--nRandom", type=int, default=2, help="random starts of the annealed search of a new unit")
    g.add_argument("--nDirect", type=int, default=32, help="random starts of a new unit without tilt (the ones that find the "
                                                           "high maxima of relu; with erf they relax to the prior at once)")
    g.add_argument("--nHop", type=int, default=12, help="restarts around the best start of a new unit")
    g.add_argument("--thr", type=float, default=3.0, help="condensed unit: readout |u_a| > thr prior standard deviations (the definition "
                                                         "of the paper, as in hmc-code); a sector with a unit below it is discarded")
    g.add_argument("--rkRefine", action="store_true", help="rk closure: continuous refinement of (rho, kappa) after the grid")
    g.add_argument("--seed", type=int, default=0, help="seed of the random starts and of the samples")
    g = p.add_argument_group("run folder")
    g.add_argument("--runsDir", type=str, default="../th-runs")
    g.add_argument("--tag", type=str, default="2fkr", help="second part of the run name (after alphaFix / NFix / PFix)")
    g.add_argument("--fresh", action="store_true", help="recompute the points already in the folder")
    g.add_argument("--point", type=int, default=None, help="compute only the i-th couple (N1, P) of the lists (0, 1, ...)")
    g.add_argument("--collect", action="store_true", help="only rebuild the output arrays from the points in the folder")
    g.add_argument("--threads", type=int, default=None, help="threads (default: SLURM_CPUS_PER_TASK, else all the cores)")
    g.add_argument("--quiet", action="store_true", help="terminal: only the lines that open and close a point and its results")
    g.add_argument("--verbose", action="store_true", help="terminal: also every step of the search (it is always in the log file)")
    g.add_argument("--log", type=str, default=None, help="name of the log file in the run folder (default: output.txt, "
                   "or output_N1_<N1>_P_<P>.txt with --point)")
    g.add_argument("--color", type=str, default="auto", choices=["auto", "always", "never"],
                   help="colours of the terminal lines (auto: only when the output is a terminal)")
    return p


def couples(N1, P):
    """The lists --N1 and --P -> list of the distinct couples (N1_i, P_i), in the order given."""
    N1, P = [int(n) for n in N1], [int(p) for p in P]
    if len(N1) == 1:
        N1 = N1 * len(P)
    if len(P) == 1:
        P = P * len(N1)
    if len(N1) != len(P):
        raise SystemExit(f"--N1 has {len(N1)} values and --P has {len(P)}: give the same number (or a single value for one of them)")
    pts = []
    for c in zip(N1, P):
        if c not in pts:
            pts.append(c)
    return pts


def scan_type(points):
    """What is kept fixed along the points -> (scan, key of the x axis)."""
    N1s, Ps = [n for n, _ in points], [p for _, p in points]
    if len(set(N1s)) == 1:
        return "NFix", "P"
    if len(set(Ps)) == 1:
        return "PFix", "N1"
    if all(p * N1s[0] == Ps[0] * n for n, p in points):
        return "alphaFix", "N1"
    return "NPlist", "P"


def parameters(argv):
    """Command line (list, or one string without 'python main.py') -> dict of the parameters of the run."""
    if isinstance(argv, str):
        argv = shlex.split(argv)
    a = build_parser().parse_args(argv)
    a.L = 1                                               # one hidden layer only
    prm = {k: getattr(a, k) for k in PARAMETER_KEYS}
    prm["labels"] = sorted(int(l) for l in a.labels)
    prm["closure"] = list(dict.fromkeys(a.closure))
    if a.s is not None:                                   # lambda_1 = s, T = T / s
        prm["l1"] = float(a.s)
        prm["T"] = a.T / a.s
    if a.task == "single_index" and prm["teacherAct"] is None:
        prm["teacherAct"] = a.act
    prm["points"] = [list(c) for c in couples(a.N1, a.P)]
    prm["scan"], prm["xaxis"] = scan_type(prm["points"])
    prm["name"] = run_name(prm)
    prm["folder"] = os.path.join(a.runsDir, prm["name"])
    prm["pointsTag"] = points_tag(prm["points"], prm["scan"])
    skip = ("--point", "--color", "--log")              # what does not change the results is not part of the command
    cmd = [s for i, s in enumerate(argv) if s not in ("--collect", "--fresh", "--quiet", "--verbose") + skip
           and not (i > 0 and argv[i - 1] in skip)]
    prm["command"] = "python3 main.py " + " ".join(shlex.quote(s) for s in cmd)
    prm["fresh"], prm["point"], prm["collect"], prm["quiet"] = a.fresh, a.point, a.collect, a.quiet
    prm["verbose"], prm["color"], prm["log"] = a.verbose, a.color, a.log
    return prm


def run_name(prm):
    tn = task_name(prm["task"], prm["labels"])
    N1s, Ps = [n for n, _ in prm["points"]], [p for _, p in prm["points"]]
    pre = f"{prm['scan']}-{prm['tag']}-{tn}_{prm['act']}_N0_{prm['N0']}"
    post = f"_L_{prm['L']}_l0_{prm['l0']}_l1_{prm['l1']}"
    if prm["scan"] == "NFix":
        name = pre + f"_N1_{N1s[0]}" + post + f"_Pt_{prm['Pt']}_T_{prm['T']}"
    elif prm["scan"] == "PFix":
        name = pre + post + f"_P_{Ps[0]}_Pt_{prm['Pt']}_T_{prm['T']}"
    elif prm["scan"] == "alphaFix":
        name = pre + f"_alpha_{Ps[0] / N1s[0]:g}" + post + f"_Pt_{prm['Pt']}_T_{prm['T']}"
    else:
        name = pre + "_N1_" + "-".join(map(str, N1s)) + post + "_P_" + "-".join(map(str, Ps)) + f"_Pt_{prm['Pt']}_T_{prm['T']}"
    if prm["task"] == "single_index" and prm["teacherAct"] not in (None, prm["act"]):
        name += f"_teacher_{prm['teacherAct']}"
    if prm["s"] is not None:
        name += f"_s_{prm['s']:g}"
    if prm["closure"] != ["clip"]:                        # what changes the result is in the name
        name += "_closure_" + "-".join(prm["closure"])
    if prm["rkRefine"] and "rk" in prm["closure"]:
        name += "_rkRefine"
    if prm["thr"] != 3.0:
        name += f"_thr_{prm['thr']:g}"
    if prm["dataSeed"] != 1234:
        name += f"_dataSeed_{prm['dataSeed']}"
    if prm["seed"] != 0:
        name += f"_seed_{prm['seed']}"
    return name


def points_tag(points, scan):
    """Short description of the couples of one command, for the names of its sbatch script and of its log:
    'P_500-1000-2000' (NFix), 'N1_250-500' (PFix), 'N1_250-500_P_500-1000' (alphaFix); '' for NPlist (the lists are
    already in the run name).  Several commands on the same line share the run folder but not this tag."""
    N1s, Ps = "-".join(str(n) for n, _ in points), "-".join(str(p) for _, p in points)
    if scan == "NPlist":
        return ""
    tag = {"NFix": f"P_{Ps}", "PFix": f"N1_{N1s}"}.get(scan, f"N1_{N1s}_P_{Ps}")
    if len(tag) > 120:
        import hashlib
        tag = f"{len(points)}points_{hashlib.md5(tag.encode()).hexdigest()[:8]}"
    return tag


# ------------------------------------------------------------------------------------------------------------
# messages: a few coloured lines on the terminal, everything in a file of the run folder
# ------------------------------------------------------------------------------------------------------------
class Log:
    CODES = dict(blue="\033[1;34m", red="\033[1;31m", yellow="\033[33m", dim="\033[2m")

    def __init__(self, color="auto", verbose=False, quiet=False):
        self.set(color, verbose, quiet)
        self.file, self.path, self.prefix = None, None, ""

    def set(self, color="auto", verbose=False, quiet=False):
        self.colors = color == "always" or (color == "auto" and sys.stdout.isatty() and "NO_COLOR" not in os.environ
                                             and os.environ.get("TERM") != "dumb")
        self.verbose, self.quiet = verbose, quiet

    def open(self, path):
        self.close()
        self.file, self.path = open(path, "a"), path

    def close(self):
        if self.file is not None:
            self.file.close()
        self.file, self.path = None, None

    def _file(self, msg):
        if self.file is not None:
            self.file.write(msg + "\n")
            self.file.flush()

    def _term(self, msg, color=None):
        for line in msg.split("\n"):
            line = self.prefix + line if line.strip() else line
            print(f"{self.CODES[color]}{line}\033[0m" if color and self.colors and line.strip() else line, flush=True)

    def say(self, msg="", color=None, term=True):
        """Terminal (coloured) and file; term=False: file only."""
        self._file(msg)
        if term:
            self._term(msg, color)

    def progress(self, msg):
        """A step of a point: file, and terminal unless --quiet."""
        self._file(msg)
        if not self.quiet:
            self._term(msg)

    def detail(self, msg):
        """The search in full: file, and terminal only with --verbose."""
        self._file(msg)
        if self.verbose:
            self._term(msg, "dim")

    def theory(self, msg, kind):
        """Messages of theory_2FKR.py (FC_1HL_2FKR.report)."""
        if kind == "detail":
            self.detail(msg)
        elif kind == "important":
            self.say("  " + msg, "yellow")
        elif kind == "summary":                         # one line for what the detail lines say in full: terminal only
            if not self.quiet and not self.verbose:
                self._term("  " + msg)
        else:
            self.progress("  " + msg)


LOG = Log()


def _duration(sec):
    sec = int(round(sec))
    if sec < 60:
        return f"{sec} s"
    if sec < 3600:
        return f"{sec // 60} min {sec % 60:02d} s"
    return f"{sec // 3600} h {sec % 3600 // 60:02d} min"


# ------------------------------------------------------------------------------------------------------------
# files
# ------------------------------------------------------------------------------------------------------------
def _write_json(path, obj):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=4)
    os.replace(tmp, path)


def _save_npy(path, arr):
    tmp = f"{path}.{os.getpid()}.tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def point_path(folder, N1, P, ext="json"):
    return os.path.join(folder, "points", f"N1_{N1}_P_{P}.{ext}")


def collect(folder, xaxis):
    """Rebuild the output arrays of the run from the points found in <folder>/points (ordered along the x axis)."""
    pdir = os.path.join(folder, "points")
    pts = []
    for fn in sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []:
        if fn.endswith(".json") and not fn.endswith(".tmp"):
            with open(os.path.join(pdir, fn)) as f:
                pts.append(json.load(f))
    if not pts:
        LOG.say(" no point in the folder yet", "yellow")
        return []
    pts.sort(key=lambda r: (r[xaxis], r["N1"], r["P"]))
    n = len(pts)
    x = np.array([r[xaxis] for r in pts], dtype=float)
    tail = np.array([[r["N1"] for r in pts], [r["P"] for r in pts]], dtype=float)

    def table(get):
        out = np.zeros((6, n))
        out[0], out[4:] = x, tail
        out[1:4] = np.array([get(r) for r in pts]).T
        return out
    _save_npy(os.path.join(folder, "trainLoss-kr.npy"), table(lambda r: r["kr"]["train"]))
    _save_npy(os.path.join(folder, "testLoss-kr.npy"), table(lambda r: r["kr"]["test"]))
    _save_npy(os.path.join(folder, "orderParams-kr.npy"), np.array([x, [r["kr"]["Q"] for r in pts], tail[0], tail[1]]))
    noIW = [(r["N1"], r["P"]) for r in pts if "iw" not in r]
    if noIW:
        LOG.say(f" infinite width: missing for the point(s) {noIW} (nan in the iw arrays); run the same command again to add it", "yellow")
    _save_npy(os.path.join(folder, "trainLoss-iw.npy"), table(lambda r: r["iw"]["train"] if "iw" in r else [np.nan] * 3))
    _save_npy(os.path.join(folder, "testLoss-iw.npy"), table(lambda r: r["iw"]["test"] if "iw" in r else [np.nan] * 3))
    for c, suf in SUFFIX.items():
        have = [r for r in pts if c in r["closures"]]
        if not have:
            continue
        if len(have) != n:
            LOG.say(f" closure {c}: only {len(have)} of the {n} points have it; its arrays contain those points only", "yellow")
        keep = np.array([c in r["closures"] for r in pts])
        tr = table(lambda r: r["closures"][c]["train"] if c in r["closures"] else [np.nan] * 3)[:, keep]
        te = table(lambda r: r["closures"][c]["test"] if c in r["closures"] else [np.nan] * 3)[:, keep]
        _save_npy(os.path.join(folder, f"trainLoss-{suf}.npy"), tr)
        _save_npy(os.path.join(folder, f"testLoss-{suf}.npy"), te)
        op = np.array([[r[xaxis], r["kr"]["Q"], r["closures"][c]["Q"], r["closures"][c]["mStar"], r["N1"], r["P"],
                        r["closures"][c]["F"][r["closures"][c]["mStar"]], len(r["closures"][c]["F"])] for r in have], dtype=float).T
        _save_npy(os.path.join(folder, f"orderParams-{suf}.npy"), op)
        nan = float("nan")

        def band(r, which):                             # sectors m* - 1, m*, m* + 1 of a point
            cl = r["closures"][c]
            return [cl["sectors"][m][which][0] if 0 <= m < len(cl["sectors"]) else nan for m in (cl["mStar"] - 1, cl["mStar"], cl["mStar"] + 1)]
        for which in ("train", "test"):
            _save_npy(os.path.join(folder, f"{which}LossBand-{suf}.npy"),
                      np.array([[r[xaxis]] + band(r, which) + [r["N1"], r["P"]] for r in have], dtype=float).T)

        def readouts(r):
            cl = r["closures"][c]
            b0, bm = r["kr"].get("bulk"), cl["sectors"][cl["mStar"]].get("bulk")
            u = np.abs(cl["sectors"][cl["mStar"]]["readouts"])
            return [r[xaxis], b0["sigma_v"] if b0 else nan, bm["sigma_v"] if bm else nan, b0["thermal"] if b0 else nan,
                    bm["thermal"] if bm else nan, r["N1"], r["P"], u.max() if len(u) else nan, u.min() if len(u) else nan]
        _save_npy(os.path.join(folder, f"readouts-{suf}.npy"), np.array([readouts(r) for r in have], dtype=float).T)
        _write_json(os.path.join(folder, f"sectors-{suf}.json"),
                    [dict(N1=r["N1"], P=r["P"], alpha=r["alpha"], Q_KR=r["kr"]["Q"], **r["closures"][c]) for r in have])
    return pts


def table_text(pts):
    """The table of all the points of a run folder (test losses, Q, m*)."""
    lines = [f" {'N1':>6s} {'P':>6s} {'alpha':>7s} | {'IW test':>9s} | {'KR test':>9s} {'Q_KR':>7s} |" + "".join(
        f" {SUFFIX[c] + ' test':>12s} {'m*':>3s} {'Q':>7s} |" for c in SUFFIX if any(c in r["closures"] for r in pts))]
    for r in pts:
        line = (f" {r['N1']:6d} {r['P']:6d} {r['alpha']:7.3f} | " + (f"{r['iw']['test'][0]:9.5f}" if "iw" in r else f"{'-':>9s}")
                + f" | {r['kr']['test'][0]:9.5f} {r['kr']['Q']:7.4f} |")
        for c in SUFFIX:
            if any(c in q["closures"] for q in pts):
                cl = r["closures"].get(c)
                line += f" {cl['test'][0]:12.5f} {cl['mStar']:3d} {cl['Q']:7.4f} |" if cl else " " * 25 + "|"
        lines.append(line)
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------------------
# the run
# ------------------------------------------------------------------------------------------------------------
def infinite_width(gp, y, yt, x, xt):
    """Infinite-width prediction (GP with the NNGP kernel K / l1: Q = 1) on the data of gp: train and test
    [mse, bias, variance].  It needs the kernel only (gp.preprocess, gp.computeTestsetKernels)."""
    gp.predict(x, sector="iw")
    train = gp.averageLoss(y)
    gp.predict(xt, sector="iw")
    return dict(train=list(train), test=list(gp.averageLoss(yt)))


def compute_point(gp, N1, P, y, yt, x, xt, prm):
    """2F-KR at one couple (N1, P): gp has already the kernel of the P training examples.  The directions of every
    sector are saved as soon as they are found (points/..._partial.npz): an interrupted point restarts from them."""
    t0 = time.time()
    gp.setN1(N1)
    partial = point_path(prm["folder"], N1, P, "partial.npz")
    resume = None
    if os.path.exists(partial) and not prm["fresh"]:
        with np.load(partial) as z:
            if "version" not in z.files or str(z["version"]) != VERSION:
                LOG.say("   checkpoint of an interrupted run found, written by another version of the code: ignored", "yellow")
            elif z["W0_m1"].shape[1] == gp.N0:
                nAlt = z["nAlt"] if "nAlt" in z.files else np.zeros(int(z["nSectors"]), dtype=int)
                line = z["line"] if "line" in z.files else np.ones(int(z["nSectors"]), dtype=bool)
                resume = [[dict(W0=z[f"W0_m{m}"], Q0=float(z["Q0"][m - 1]), J=float(z["J"][m - 1]), start=str(z["start"][m - 1]),
                                line=bool(line[m - 1]))]
                          + [dict(W0=z[f"alt_m{m}_{k}"], Q0=float(z[f"altQ0_m{m}"][k]), J=float(z[f"altJ_m{m}"][k]), start=str(z[f"altStart_m{m}"][k]),
                                  line=bool(z[f"altLine_m{m}"][k])) for k in range(int(nAlt[m - 1]))] for m in range(1, int(z["nSectors"]) + 1)]
                LOG.say(f"   checkpoint of an interrupted run found: the search restarts after the sector m = {len(resume)}", "yellow")

    def checkpoint(sectors):
        secs = sectors[1:]
        tmp = partial[:-4] + f".{os.getpid()}.tmp.npz"
        alt = {}                                        # the other parents of the next sector
        for s in secs:
            for k, a in enumerate(s.get("alts", [])):
                alt[f"alt_m{s['m']}_{k}"] = a["W0"]
            alt[f"altQ0_m{s['m']}"] = np.array([a["Q0"] for a in s.get("alts", [])])
            alt[f"altJ_m{s['m']}"] = np.array([a["J"] for a in s.get("alts", [])])
            alt[f"altStart_m{s['m']}"] = np.array([a["start"] for a in s.get("alts", [])], dtype=str)
            alt[f"altLine_m{s['m']}"] = np.array([a["line"] for a in s.get("alts", [])], dtype=bool)
        np.savez(tmp, version=VERSION, nSectors=len(secs), Q0=np.array([s["Q0"] for s in secs]), J=np.array([s["J"] for s in secs]),
                 start=np.array([s["start"] for s in secs]), nAlt=np.array([len(s.get("alts", [])) for s in secs]),
                 line=np.array([s.get("line", True) for s in secs], dtype=bool),
                 **{f"W0_m{s['m']}": s["W0"] for s in secs}, **alt)
        os.replace(tmp, partial)
    gp.optimize(Q0=1.0, resume=resume, checkpoint=checkpoint)
    res = dict(N1=int(N1), P=int(P), alpha=P / N1, N0=prm["N0"], l0=prm["l0"], l1=prm["l1"], T=prm["T"], act=prm["act"],
               Pt=int(len(yt)), settings={k: prm[k] for k in SETTINGS}, version=VERSION, closures={})
    gp.predict(x, sector="kr")
    krTrain = gp.averageLoss(y)
    gp.predict(xt, sector="kr")
    res["kr"] = dict(Q=gp.optQ_KR, train=list(krTrain), test=list(gp.averageLoss(yt)), bulk=gp.sectors[0][gp.closures[0]]["bulk"])
    res["iw"] = infinite_width(gp, y, yt, x, xt)
    for c in gp.closures:
        gp.set_closure(c)
        gp.predict(x)
        train = gp.averageLoss(y)
        gp.predict(xt)
        test = gp.averageLoss(yt)
        sectors = []
        for sec in gp.sectors:
            m, s = sec["m"], sec[c]
            gp.predict(x, sector=m)
            tr = gp.averageLoss(y)
            gp.predict(xt, sector=m)
            te = gp.averageLoss(yt)
            sectors.append(dict(m=m, F=s["F"], Q=s["Q"], Q0=sec["Q0"], L=s["L"], R=s["R"], KL=s["KL"], E=s["E"], pi=float(gp.pi[m]),
                                train=list(tr), test=list(te), readouts=[float(u) for u in s["u"]], bulk=s["bulk"],
                                norms=[float(v) for v in sec.get("norms", [])], basins=sec["basins"], logAssign=sec["logAssign"],
                                J=sec["J"], start=sec.get("start", ""), info=s["info"]))
        res["closures"][c] = dict(mStar=gp.mStar, Q=gp.optQ, F=[float(f) for f in gp.F], pi=[float(p) for p in gp.pi],
                                  train=list(train), test=list(test),
                                  train_mStar=sectors[gp.mStar]["train"], test_mStar=sectors[gp.mStar]["test"], sectors=sectors)
    res["time"] = time.time() - t0
    W0 = {f"W0_m{sec['m']}": sec["W0"] for sec in gp.sectors}
    return res, W0


def result_text(res):
    """The results of a point: one line per prediction (shown in yellow), then the losses in full for the file."""
    rows = [("infinite width", res["iw"]["test"][0], res["iw"]["train"][0], "1", "")] if "iw" in res else []
    rows.append(("KR", res["kr"]["test"][0], res["kr"]["train"][0], f"{res['kr']['Q']:.4f}", ""))
    for c, cl in res["closures"].items():
        u = np.round(np.sort(np.abs(cl["sectors"][cl["mStar"]]["readouts"]))[::-1], 1)
        rows.append((f"2F-KR{' (rk)' if c == 'rk' else ''}, m* = {cl['mStar']}", cl["test"][0], cl["train"][0], f"{cl['Q']:.4f}",
                     f"   F = {np.round(cl['F'], 1)}" + (f"   readouts {u}" if len(u) else "")))
    short = "\n".join([f"   {'':18s} {'test':>9s} {'train':>9s} {'Q':>7s}"]
                      + [f"   {n:18s} {te:9.5f} {tr:9.5f} {q:>7s}{extra}" for n, te, tr, q, extra in rows])
    full = []
    for c, cl in res["closures"].items():
        sec = cl["sectors"][cl["mStar"]]
        full += [f"   [{SUFFIX[c]}] readouts (prior standard deviations) | condensed {np.round(np.sort(np.abs(sec['readouts']))[::-1], 2)}, "
                 f"bulk sigma_v {sec['bulk']['sigma_v']:.4f} (KR {res['kr']['bulk']['sigma_v']:.4f})",
                 f"   [{SUFFIX[c]}] train | mse {cl['train'][0]:.6f}, bias {cl['train'][1]:.6f}, variance {cl['train'][2]:.6f}   (KR mse {res['kr']['train'][0]:.6f})",
                 f"   [{SUFFIX[c]}] test  | mse {cl['test'][0]:.6f}, bias {cl['test'][1]:.6f}, variance {cl['test'][2]:.6f}   (KR mse {res['kr']['test'][0]:.6f})"]
    return short, "\n".join(full)


def run(prm):
    """Returns the list of the points that failed."""
    import traceback

    import torch
    from data import make_data
    from theory_2FKR import FC_1HL_2FKR

    import theory_2FKR
    assert theory_2FKR.VERSION == VERSION, "main.py and theory_2FKR.py are not the same version"
    folder = prm["folder"]
    beginTime = time.time()
    if _THREADS is not None:
        torch.set_num_threads(_THREADS)
    LOG.detail(f" threads : {torch.get_num_threads()}\n")
    for k, v in prm.items():
        if k not in ("command", "folder", "name", "runsDir", "points", "fresh", "point", "collect", "quiet", "verbose", "color", "log"):
            LOG.detail(f" {k}: {v}")
    LOG.detail("")

    todo = prm["points"] if prm["point"] is None else [prm["points"][prm["point"]]]
    done, addIW = [], []
    for c in todo:                                      # a point is done if it is in the folder with these closures
        if prm["fresh"] or not os.path.exists(point_path(folder, *c)):
            continue
        with open(point_path(folder, *c)) as f:
            old = json.load(f)
        if not all(k in old["closures"] for k in prm["closure"]):
            LOG.say(f" point {tuple(c)}: in the folder without the closure(s) {prm['closure']}: recomputed", "yellow")
            continue
        if old.get("settings", {}).get("maxM", prm["maxM"]) == 0 and prm["maxM"] > 0:
            LOG.say(f" point {tuple(c)}: in the folder with --maxM 0 (infinite width and KR only): recomputed", "yellow")
            continue
        diff = {k: (old.get("settings", {}).get(k), prm[k]) for k in SETTINGS if old.get("settings", {}).get(k, prm[k]) != prm[k]}
        if old.get("version") != VERSION:
            diff["version of theory_2FKR.py"] = (old.get("version", "before 2026-12-01b"), VERSION)
        if diff:
            LOG.say(f" NOTE point {tuple(c)}: kept as found in the folder, where it was computed with "
                    + ", ".join(f"{k} = {v[0]} (now {v[1]})" for k, v in diff.items()) + "; --fresh recomputes it", "yellow")
        done.append(c)
        if "iw" not in old:                             # saved before the infinite-width prediction was added
            addIW.append(c)
    todo = [c for c in todo if c not in done]
    one = prm["point"] is not None                      # a parallel task: on the terminal only the lines of its point
    LOG.say(f" points     : {' '.join(str(tuple(c)) for c in prm['points'])}" + (f"   (--point {prm['point']})" if one else ""), term=not one)
    LOG.say(f" to do      : {len(todo)} to compute" + (" (--fresh)" if prm["fresh"] else "") + f", {len(done)} point(s) already in the folder"
            + (f" {[tuple(c) for c in done]}" if done else "")
            + (f"; infinite width to add to {[tuple(c) for c in addIW]}" if addIW else ""), term=not one or not todo)

    # the kernel depends on the P training examples only: the couples with the same P share it
    same_data = lambda c: (c[1],) if prm["task"] != "synthetic_1hl" else tuple(c)
    groups = {}
    for c in todo + addIW:
        groups.setdefault(same_data(c), []).append(c)
    nTodo, iPoint, failed = len(todo), 0, []
    for key, cs in groups.items():
        gp, ready = None, False
        for N1, P in cs:
            upgrade = [N1, P] in addIW
            tPoint = time.time()
            if not upgrade:
                iPoint += 1
            LOG.say("")
            LOG.say(f"== N1 = {N1}, P = {P}  (alpha = {P / N1:g})" + ("  infinite width only" if upgrade else f"  point {iPoint} of {nTodo}" if not one else "") + " ==", "blue")
            try:
                if gp is None:                          # data and kernel of this P, shared by the couples of the group
                    t0 = time.time()
                    x, y, xt, yt = make_data(prm["task"], prm["N0"], N1, prm["act"], P, prm["Pt"], labels=prm["labels"],
                                             dataSeed=prm["dataSeed"], dataDir=prm["dataDir"], teacherAct=prm["teacherAct"])
                    x, y, xt, yt = (np.asarray(a, dtype=np.float64) for a in (x, y, xt, yt))
                    LOG.progress(f"   data: x {x.shape}, y {y.shape} (mean {y.mean():.3f}), xt {xt.shape}  [{time.time() - t0:.1f}s]")
                    if len(x) != P:
                        LOG.say(f"   WARNING: only {len(x)} training examples available (P = {P} requested)", "yellow")
                    gp = FC_1HL_2FKR(N1=N1, T=prm["T"], l0=prm["l0"], l1=prm["l1"], act=prm["act"], closure=prm["closure"],
                                     maxM=prm["maxM"], patience=prm["patience"], nSamples=prm["nSamples"], nJoint=prm["nJoint"],
                                     nParents=prm["nParents"], nRandom=prm["nRandom"], nDirect=prm["nDirect"], nHop=prm["nHop"],
                                     thr=prm["thr"], rkRefine=prm["rkRefine"], seed=prm["seed"], verbose=False)
                    gp.report = LOG.theory
                    gp.preprocess(x, y)
                    gp.computeTestsetKernels(xt)
                    ready = True
                else:
                    LOG.progress(f"   data and kernel: those of the previous point (same P)")
                if upgrade:                             # only the infinite width is missing: the rest of the point is kept
                    with open(point_path(folder, N1, P)) as f:
                        res = json.load(f)
                    res["iw"] = infinite_width(gp, y, yt, x, xt)
                    _write_json(point_path(folder, N1, P), res)
                    LOG.say(f"   infinite width added to the point in the folder: test {res['iw']['test'][0]:.5f}, train {res['iw']['train'][0]:.5f}", "yellow")
                else:
                    res, W0 = compute_point(gp, N1, P, y, yt, x, xt, prm)
                    os.makedirs(os.path.join(folder, "points"), exist_ok=True)
                    np.savez(point_path(folder, N1, P, "npz"), **W0)
                    _write_json(point_path(folder, N1, P), res)
                    if os.path.exists(point_path(folder, N1, P, "partial.npz")):
                        os.remove(point_path(folder, N1, P, "partial.npz"))
                    short, full = result_text(res)
                    LOG.say(short, "yellow")
                    LOG.detail(full)
                collect(folder, prm["xaxis"])           # the arrays are rebuilt after every point
                LOG.say(f"== N1 = {N1}, P = {P}  finished in {_duration(time.time() - tPoint)}  (total {_duration(time.time() - beginTime)}) ==", "red")
            except Exception as e:                      # the run goes on with the next point
                failed.append((N1, P))
                LOG.detail(traceback.format_exc())
                LOG.say(f"== N1 = {N1}, P = {P}  FAILED after {_duration(time.time() - tPoint)}: {type(e).__name__}: {e}"
                        + (f"  (traceback in {os.path.basename(LOG.path)})" if LOG.path else "") + " ==", "red")
                if not ready:
                    gp = None                           # data or kernel failed: computed again for the next couple
        del gp
    pts = collect(folder, prm["xaxis"])
    if pts and prm["point"] is None:                    # with --point the table is left to --collect
        LOG.say("")
        LOG.say(f" {len(pts)} point(s) in {folder}")
        LOG.say(table_text(pts))
    LOG.say("", term=not one)
    LOG.say(f"== run finished in {_duration(time.time() - beginTime)}: {nTodo - len(failed)} point(s) computed"
            + (f", {len(failed)} FAILED {failed}" if failed else "") + (f"; log: {os.path.basename(LOG.path)} in the run folder" if LOG.path else "") + " ==",
            "red", term=not one)
    return failed


# ------------------------------------------------------------------------------------------------------------
def main():
    prm = parameters(sys.argv[1:])
    folder = prm["folder"]
    pjson = os.path.join(folder, "parameters.json")
    os.makedirs(os.path.join(folder, "points"), exist_ok=True)
    LOG.set(prm["color"], prm["verbose"], prm["quiet"])
    log = prm["log"] or "output.txt"
    if prm["point"] is not None:                        # a parallel task of an sbatch script: its own log file
        N1, P = prm["points"][prm["point"]]
        log = prm["log"] or f"output_N1_{N1}_P_{P}.txt"
        LOG.prefix = f"[{N1}, {P}] "                    # the tasks write the same terminal / report file
    LOG.open(os.path.join(folder, os.path.basename(log)))
    LOG._file(f"\n{'=' * 110}\n {time.strftime('%Y-%m-%d %H:%M:%S')}   {prm['command']}" + ("  --collect" if prm["collect"] else "")
              + (f"  --point {prm['point']}" if prm["point"] is not None else "") + f"\n{'=' * 110}")
    LOG.say(f" run folder : {folder}", term=prm["point"] is None)
    if prm["point"] is None:
        LOG._term(f" log        : {os.path.basename(LOG.path)} in the run folder (every step of the search is written there)")
    if prm["collect"]:
        pts = collect(folder, prm["xaxis"])
        if pts:
            LOG.say(f" arrays rebuilt from {len(pts)} point(s)", "yellow")
            LOG.say(table_text(pts))
        LOG.close()
        return
    old = {}
    if os.path.exists(pjson):
        with open(pjson) as f:
            old = json.load(f)
    out = {k: v for k, v in prm.items() if k not in ("fresh", "point", "collect", "quiet", "verbose", "color", "log")}
    out["created"] = old.get("created", time.strftime("%Y-%m-%d %H:%M:%S"))
    out["allPoints"] = old.get("allPoints", []) + [c for c in prm["points"] if c not in old.get("allPoints", [])]
    out["commands"] = old.get("commands", []) + ([prm["command"]] if prm["command"] not in old.get("commands", []) else [])
    _write_json(pjson, out)
    try:
        failed = run(prm)
    except KeyboardInterrupt:
        LOG.say("== run interrupted: the points already saved are kept, the same command continues from the last sector found ==", "red")
        LOG.close()
        sys.exit(130)
    except Exception as e:                              # outside the points (the points have their own FAILED line)
        import traceback
        LOG.detail(traceback.format_exc())
        LOG.say(f"== run FAILED: {type(e).__name__}: {e}  (traceback in {os.path.basename(LOG.path)}) ==", "red")
        LOG.close()
        sys.exit(1)
    LOG.close()
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
