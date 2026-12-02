"""
test_main.py -- the command line of main.py: couples, names (alphaFix / NFix / PFix / NPlist), output files,
restart, --point / --collect, terminal lines and log files, a point that fails; KR columns against the formulas of deepbays.rkgp.FC_1HL written out in numpy.
Uses a Gaussian-input single-index teacher (no dataset needed).  Run from th-code/tests:   python test_main.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
import numpy as np
from scipy.optimize import minimize

import main
from data import make_data
import kernels

fails = []


def check(name, ok, info=""):
    print(f"{'OK  ' if ok else 'FAIL'} {name}  {info}")
    if not ok:
        fails.append(name)


# ---------------- couples and names
P = main.parameters
base = "--task mnist --labels 4 9 "
p = P(base + "--N1 1000 --P 500 1000 2000")
check("N1 fixed -> NFix, x axis P", p["scan"] == "NFix" and p["xaxis"] == "P" and p["points"] == [[1000, 500], [1000, 1000], [1000, 2000]], p["name"])
check("NFix name", p["name"] == "NFix-2fkr-mnist49_erf_N0_784_N1_1000_L_1_l0_1.0_l1_1.0_Pt_1000_T_0.05")
p = P(base + "--N1 250 500 1000 --P 2000")
check("P fixed -> PFix, x axis N1", p["scan"] == "PFix" and p["xaxis"] == "N1" and p["points"] == [[250, 2000], [500, 2000], [1000, 2000]], p["name"])
check("PFix name", p["name"] == "PFix-2fkr-mnist49_erf_N0_784_L_1_l0_1.0_l1_1.0_P_2000_Pt_1000_T_0.05")
p = P(base + "--N1 500 1000 2000 --P 1000 2000 4000")
check("P/N1 fixed -> alphaFix", p["scan"] == "alphaFix" and p["xaxis"] == "N1", p["name"])
check("alphaFix name", p["name"] == "alphaFix-2fkr-mnist49_erf_N0_784_alpha_2_L_1_l0_1.0_l1_1.0_Pt_1000_T_0.05")
p = P(base + "--N1 300 600 900 --P 100 200 300")
check("alphaFix with non-integer alpha", p["scan"] == "alphaFix" and "_alpha_0.333333_" in p["name"], p["name"])
p = P(base + "--N1 500 1000 --P 1000 3000")
check("nothing fixed -> NPlist", p["scan"] == "NPlist" and "_N1_500-1000_" in p["name"] and "_P_1000-3000_" in p["name"], p["name"])
p = P(base + "--N1 1000 --P 1000")
check("single couple -> NFix", p["scan"] == "NFix")
p = P("--task mnist --labels 0 1 --act relu --N1 1000 --P 1000 --s 16")
check("--s: l1 = s, T = T/s, in the name", p["l1"] == 16.0 and abs(p["T"] - 0.05 / 16) < 1e-15 and p["name"].endswith("_l1_16.0_Pt_1000_T_0.003125_s_16"), p["name"])
try:
    P(base + "--N1 500 1000 --P 1000 2000 4000")
    check("different lengths are refused", False)
except SystemExit:
    check("different lengths are refused", True)
a, b = P(base + "--N1 1000 --P 500 1000"), P(base + "--N1 1000 --P 4000")
check("runs on the same line share the folder (points accumulate) but not the tag of their couples",
      a["name"] == b["name"] and a["pointsTag"] == "P_500-1000" and b["pointsTag"] == "P_4000")
check("tags of the couples: PFix, alphaFix, NPlist", P(base + "--N1 250 500 --P 2000")["pointsTag"] == "N1_250-500"
      and P(base + "--N1 250 500 --P 500 1000")["pointsTag"] == "N1_250-500_P_500-1000" and P(base + "--N1 250 500 --P 500 4000")["pointsTag"] == "")
check("what changes the result is in the name: closure, rkRefine, thr",
      P(base + "--N1 1000 --P 1000 --closure clip rk")["name"].endswith("_T_0.05_closure_clip-rk")
      and P(base + "--N1 1000 --P 1000 --closure rk --rkRefine --thr 2")["name"].endswith("_T_0.05_closure_rk_rkRefine_thr_2")
      and P(base + "--N1 1000 --P 1000 --closure clip --maxM 3 --nSamples 32")["name"] == P(base + "--N1 1000 --P 1000")["name"])

# ---------------- a real run on a small teacher problem
tmp = tempfile.mkdtemp()
runs = os.path.join(tmp, "th-runs")
common = f"--task single_index --N0 30 --Pt 200 --T 0.02 --runsDir {runs} --maxM 2 --nSamples 16"


def call(args):
    r = subprocess.run([sys.executable, "-W", "ignore", "main.py"] + args.split(), cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-3000:])
    return r


def last_log(path):
    """The part of a log file written by the last command (the file is appended)."""
    return open(path).read().split("=" * 110)[-1]


ESC = "\033["
r = call(f"{common} --N1 100 200 400 --P 150 300 600 --closure clip rk")
r0 = r
prm = main.parameters(f"{common} --N1 100 200 400 --P 150 300 600 --closure clip rk")
folder = prm["folder"]
check("alphaFix run finished", r.returncode == 0, os.path.basename(folder))
files = sorted(os.listdir(folder))
expected = ["orderParams-2fkr-rk.npy", "orderParams-2fkr.npy", "orderParams-kr.npy", "output.txt", "parameters.json", "points", "readouts-2fkr-rk.npy",
            "readouts-2fkr.npy", "sectors-2fkr-rk.json", "sectors-2fkr.json", "testLoss-2fkr-rk.npy", "testLoss-2fkr.npy", "testLoss-iw.npy",
            "testLoss-kr.npy", "testLossBand-2fkr-rk.npy", "testLossBand-2fkr.npy", "trainLoss-2fkr-rk.npy", "trainLoss-2fkr.npy",
            "trainLoss-iw.npy", "trainLoss-kr.npy", "trainLossBand-2fkr-rk.npy", "trainLossBand-2fkr.npy"]
check("output files", files == expected, str(files))
log = open(os.path.join(folder, "output.txt")).read()
out = r0.stdout.splitlines()
check("terminal: a line that opens and one that closes every point, its results, the final line; no colours when not a terminal",
      sum(l.startswith("== N1 = ") and "point" in l for l in out) == 3 and sum("finished in" in l and l.startswith("== N1 = ") for l in out) == 3
      and sum(l.strip().startswith("2F-KR, m* =") for l in out) == 3 and sum(l.strip().startswith("infinite width  ") for l in out) == 3
      and out[-1].startswith("== run finished in") and "3 point(s) computed" in out[-1] and ESC not in r0.stdout, f"{len(out)} lines")
check("terminal: the steps of the search are not printed", "[clip] from" not in r0.stdout and "joint relaxation" not in r0.stdout
      and "new unit," not in r0.stdout and "nSamples:" not in r0.stdout and len(out) < 80, f"{len(out)} lines")
check("output.txt in the run folder: command, parameters, every step of the search, the terminal lines, no colour codes",
      "[clip] from" in log and "new unit," in log and " nSamples: 16" in log and "python3 main.py --task single_index" in log
      and all(l in log for l in out if l.strip() and not l.startswith((" log ", "   KR saddle", "   sector m = 1: F", "   sector m = 2: F")))
      and ESC not in log and len(log.splitlines()) > 2 * len(out),
      f"{len(log.splitlines())} lines")
check("one line per sector on the terminal, not repeated in the log", sum(l.startswith("   sector m = 1: F = ") for l in out) == 3
      and "   sector m = 1: F = " not in log and "[2FKR] sector m = 1: F = " in log)
kr = np.load(os.path.join(folder, "testLoss-kr.npy"))
fk = np.load(os.path.join(folder, "testLoss-2fkr.npy"))
op = np.load(os.path.join(folder, "orderParams-2fkr.npy"))
iw = np.load(os.path.join(folder, "testLoss-iw.npy"))
iwTr = np.load(os.path.join(folder, "trainLoss-iw.npy"))
opk = np.load(os.path.join(folder, "orderParams-kr.npy"))
check("iw arrays: the same rows and points as kr; orderParams-kr rows [x, Q_KR, N1, P]",
      iw.shape == kr.shape and iwTr.shape == kr.shape and np.array_equal(iw[[0, 4, 5]], kr[[0, 4, 5]]) and np.allclose(iw[1], iw[2] + iw[3])
      and opk.shape == (4, 3) and np.array_equal(opk[1], op[1]) and np.array_equal(opk[[0, 2, 3]], kr[[0, 4, 5]]))
check("arrays: 6 rows [x, mse, bias, var, N1, P], x = N1 for alphaFix", kr.shape == (6, 3) and np.array_equal(kr[0], [100, 200, 400])
      and np.array_equal(kr[4], [100, 200, 400]) and np.array_equal(kr[5], [150, 300, 600]))
check("mse = bias + variance", np.allclose(kr[1], kr[2] + kr[3]) and np.allclose(fk[1], fk[2] + fk[3]))
check("orderParams rows [x, Q_KR, Q, m*, N1, P, F(m*), nSectors]", op.shape == (8, 3) and np.all(op[3] >= 0) and np.all(op[6] >= 0))
sec = json.load(open(os.path.join(folder, "sectors-2fkr.json")))
check("sectors json: one entry per point, sector 0 = KR", len(sec) == 3 and all(abs(s["sectors"][0]["test"][0] - k) < 1e-12 for s, k in zip(sec, kr[1])))
band = np.load(os.path.join(folder, "testLossBand-2fkr.npy"))
ms = op[3].astype(int)
check("band rows [x, mse(m*-1), mse(m*), mse(m*+1), N1, P]: the sectors of the json, nan where there is none",
      band.shape == (6, 3) and all(abs(band[2, j] - sec[j]["sectors"][ms[j]]["test"][0]) < 1e-12 for j in range(3))
      and all((np.isnan(band[1, j]) if ms[j] == 0 else abs(band[1, j] - sec[j]["sectors"][ms[j] - 1]["test"][0]) < 1e-12) for j in range(3))
      and all((np.isnan(band[3, j]) if ms[j] + 1 >= len(sec[j]["sectors"]) else abs(band[3, j] - sec[j]["sectors"][ms[j] + 1]["test"][0]) < 1e-12) for j in range(3)))
ro = np.load(os.path.join(folder, "readouts-2fkr.npy"))
check("readouts rows [x, sigma_v KR, sigma_v 2F-KR, 1/(1+M) KR, 1/(1+M) 2F-KR, N1, P, max |u|, min |u|]: sigma_v^2 + 1/(1+M) = Q (Eq. 4)",
      ro.shape == (9, 3) and np.allclose(ro[1] ** 2 + ro[3], op[1], rtol=1e-10) and np.allclose(ro[2] ** 2 + ro[4], op[2], rtol=1e-10)
      and all((np.isnan(ro[7, j]) if ms[j] == 0 else ro[8, j] > 3.0) for j in range(3)), f"sigma_v KR {np.round(ro[1], 3)}, 2F-KR {np.round(ro[2], 3)}")
print("     KR test", np.round(kr[1], 5), " 2F-KR test", np.round(fk[1], 5), " m*", op[3], " Q_KR", np.round(op[1], 4), " Q", np.round(op[2], 4))

# KR columns against deepbays.rkgp.FC_1HL (effectiveAction / optimize / predict / averageLoss written out)
for j, (N1, Pn) in enumerate(prm["points"]):
    x, y, xt, yt = (np.asarray(a, dtype=np.float64) for a in make_data("single_index", 30, N1, "erf", Pn, 200, teacherAct="erf"))
    C = x @ x.T / 30
    K = kernels.computeKmatrix(C, kernels.kernel_erf)
    ev, U = np.linalg.eigh(K)
    yT = U.T @ y
    S = lambda q: q - np.log(q) + np.sum(np.log(0.02 + q * ev)) / N1 + np.sum(yT ** 2 / (0.02 + q * ev)) / N1
    Q = minimize(S, 1.0, bounds=((1e-8, np.inf),), tol=1e-12).x.item()
    C0 = np.einsum("ij,ij->i", xt, xt) / 30
    K0 = kernels.kernel_erf(C0, C0, C0)
    K0X = kernels.kernel_erf(C0[:, None], xt @ x.T / 30, np.diag(C)[None, :])
    invA = np.linalg.inv(Q * K + 0.02 * np.eye(Pn))
    Yp = Q * K0X @ invA @ y
    var = Q * K0 - np.sum(Q * K0X @ invA * (Q * K0X), axis=1)
    check(f"KR at (N1, P) = ({N1}, {Pn}) == deepbays FC_1HL: Q, test mse / bias / variance",
          abs(op[1, j] - Q) < 1e-5 * Q and np.allclose(kr[1:4, j], [np.mean((yt - Yp) ** 2 + var), np.mean((yt - Yp) ** 2), np.mean(var)], rtol=2e-5),
          f"Q {op[1, j]:.6f} / {Q:.6f}, mse {kr[1, j]:.6f} / {np.mean((yt - Yp) ** 2 + var):.6f}")
    invA = np.linalg.inv(K + 0.02 * np.eye(Pn))                           # infinite width: the same formulas at Q = 1
    Yp, var = K0X @ invA @ y, K0 - np.sum(K0X @ invA * K0X, axis=1)
    Ytr, vtr = K @ invA @ y, np.diag(K) - np.sum(K @ invA * K, axis=1)
    check(f"infinite width at P = {Pn} == GP with the NNGP kernel: test and train mse / bias / variance",
          np.allclose(iw[1:4, j], [np.mean((yt - Yp) ** 2 + var), np.mean((yt - Yp) ** 2), np.mean(var)], rtol=1e-8)
          and np.allclose(iwTr[1:4, j], [np.mean((y - Ytr) ** 2 + vtr), np.mean((y - Ytr) ** 2), np.mean(vtr)], rtol=1e-8),
          f"test mse {iw[1, j]:.6f} / {np.mean((yt - Yp) ** 2 + var):.6f}")

# restart: nothing is recomputed; --point / --collect; a new couple on the same line is added
t0 = os.path.getmtime(os.path.join(folder, "points", "N1_200_P_300.json"))
r = call(f"{common} --N1 100 200 400 --P 150 300 600 --closure clip rk")
check("restart: points already in the folder are skipped", "3 point(s) already in the folder" in r.stdout and "0 to compute" in r.stdout
      and os.path.getmtime(os.path.join(folder, "points", "N1_200_P_300.json")) == t0)
r = call(f"{common} --N1 100 200 400 800 --P 150 300 600 1200 --closure clip rk --point 3")
kr2 = np.load(os.path.join(folder, "testLoss-kr.npy"))
check("--point 3 adds the 4th couple to the same folder and arrays", r.returncode == 0 and kr2.shape == (6, 4) and np.array_equal(kr2[0], [100, 200, 400, 800])
      and np.allclose(kr2[:, :3], kr))
lp = os.path.join(folder, "output_N1_800_P_1200.txt")
check("--point: its own log file, and the couple in front of the terminal lines", os.path.exists(lp) and "[clip] from" in open(lp).read()
      and "[800, 1200] == N1 = 800, P = 1200" in r.stdout and all(l.startswith("[800, 1200] ") for l in r.stdout.splitlines() if l.strip())
      and "run folder" not in r.stdout and "run finished" not in r.stdout and "run finished" in open(lp).read()
      and "P = 1200" not in open(os.path.join(folder, "output.txt")).read())
os.remove(os.path.join(folder, "testLoss-kr.npy"))
r = call(f"{common} --N1 100 200 400 800 --P 150 300 600 1200 --closure clip rk --collect")
check("--collect rebuilds the arrays", r.returncode == 0 and np.allclose(np.load(os.path.join(folder, "testLoss-kr.npy")), kr2))
tab = last_log(os.path.join(folder, "output.txt"))
check("--collect: the table of the points on the terminal and in output.txt", "arrays rebuilt from 4 point(s)" in r.stdout and "arrays rebuilt from 4 point(s)" in tab
      and sum(l.split()[:2] == ["800", "1200"] for l in tab.splitlines()) == 1 and "IW test" in tab and "IW test" in r.stdout)
r = call(f"{common} --N1 100 200 400 --P 150 300 600 --closure clip rk --point 1 --fresh")
check("--fresh recomputes a point (same result: fixed seeds)", r.returncode == 0 and "1 to compute (--fresh)" in last_log(os.path.join(folder, "output_N1_200_P_300.txt"))
      and os.path.getmtime(os.path.join(folder, "points", "N1_200_P_300.json")) > t0
      and np.allclose(np.load(os.path.join(folder, "testLoss-2fkr.npy"))[:, 1], fk[:, 1], rtol=1e-6))

r = call(f"{common} --N1 100 200 400 --P 150 300 600 --closure clip rk --nSamples 32 --point 0")
check("a point found in the folder with other settings is kept, with a note", r.returncode == 0 and "0 to compute" in r.stdout
      and "NOTE point (100, 150)" in r.stdout and "nSamples = 16 (now 32)" in r.stdout)

# a point saved without the infinite width (older main.py): only the infinite width is added to it
pj1 = os.path.join(folder, "points", "N1_200_P_300.json")
d1 = json.load(open(pj1))
iw1 = d1.pop("iw")
json.dump(d1, open(pj1, "w"))
r = call(f"{common} --N1 100 200 400 --P 150 300 600 --closure clip rk --collect")
check("--collect with a point without the infinite width: nan in the iw arrays, with a note",
      r.returncode == 0 and "infinite width: missing for the point(s) [(200, 300)]" in r.stdout
      and np.isnan(np.load(os.path.join(folder, "testLoss-iw.npy"))[1, 1]))
r = call(f"{common} --N1 100 200 400 --P 150 300 600 --closure clip rk")
d2 = json.load(open(pj1))
check("the same command adds the infinite width to that point and keeps the rest",
      r.returncode == 0 and "infinite width to add to [(200, 300)]" in r.stdout and "0 to compute" in r.stdout
      and np.allclose(d2["iw"]["test"], iw1["test"], rtol=1e-12) and {k: v for k, v in d2.items() if k != "iw"} == d1
      and np.allclose(np.load(os.path.join(folder, "testLoss-iw.npy"))[:, :3], iw, rtol=1e-12))

# a point computed by another version of theory_2FKR.py is kept, with a note
pj0 = os.path.join(folder, "points", "N1_100_P_150.json")
d0 = json.load(open(pj0))
ver = d0.pop("version")
json.dump(d0, open(pj0, "w"))
r = call(f"{common} --N1 100 200 400 --P 150 300 600 --closure clip rk --point 0")
check("a point of an older version of the code is kept, with a note", ver == main.VERSION and r.returncode == 0 and "0 to compute" in r.stdout
      and "NOTE point (100, 150)" in r.stdout and "version of theory_2FKR.py = before 2026-12-01b" in r.stdout)
d0["version"] = ver
json.dump(d0, open(pj0, "w"))

# interrupted point: a checkpoint with the first sector only (as left by a job killed during the search of m = 2)
pj = os.path.join(folder, "points", "N1_400_P_600.json")
ref = json.load(open(pj))
W = np.load(os.path.join(folder, "points", "N1_400_P_600.npz"))
sec1 = ref["closures"]["clip"]["sectors"][1]
ckpt = dict(nSectors=1, Q0=np.array([sec1["Q0"]]), J=np.array([sec1["J"]]), start=np.array([sec1["start"]]), W0_m1=W["W0_m1"])
np.savez(os.path.join(folder, "points", "N1_400_P_600.partial.npz"), version=main.VERSION, **ckpt)
os.remove(pj)
r = call(f"{common} --N1 100 200 400 --P 150 300 600 --closure clip rk --point 2")
new = json.load(open(pj)) if os.path.exists(pj) else None
check("interrupted point: restart from the checkpoint of its sectors, same result",
      r.returncode == 0 and "restarts after the sector m = 1" in r.stdout and new is not None
      and "directions from the checkpoint" in last_log(os.path.join(folder, "output_N1_400_P_600.txt"))
      and np.allclose(new["closures"]["clip"]["F"], ref["closures"]["clip"]["F"], atol=1e-6)
      and np.allclose(new["closures"]["clip"]["test"], ref["closures"]["clip"]["test"], rtol=1e-8)
      and not os.path.exists(os.path.join(folder, "points", "N1_400_P_600.partial.npz")),
      f"F {np.round(ref['closures']['clip']['F'], 3)}")

np.savez(os.path.join(folder, "points", "N1_400_P_600.partial.npz"), **ckpt)        # as written by an older version
os.remove(pj)
r = call(f"{common} --N1 100 200 400 --P 150 300 600 --closure clip rk --point 2")
check("a checkpoint written by another version of the code is ignored", r.returncode == 0 and "another version of the code: ignored" in r.stdout
      and "directions from the checkpoint" not in last_log(os.path.join(folder, "output_N1_400_P_600.txt")) and os.path.exists(pj))

# N fixed and P fixed runs: x axis and sharing of the kernel
r = call(f"{common} --N1 200 --P 600 150 300")
f2 = main.parameters(f"{common} --N1 200 --P 600 150 300")["folder"]
a = np.load(os.path.join(f2, "testLoss-2fkr.npy"))
check("NFix run: columns ordered by P", r.returncode == 0 and os.path.basename(f2).startswith("NFix-") and np.array_equal(a[0], [150, 300, 600]) and np.array_equal(a[4], [200, 200, 200]))
r = call(f"{common} --N1 400 100 200 --P 300")
f3 = main.parameters(f"{common} --N1 400 100 200 --P 300")["folder"]
a = np.load(os.path.join(f3, "testLoss-kr.npy"))
check("PFix run: columns ordered by N1, one kernel for all the couples", r.returncode == 0 and os.path.basename(f3).startswith("PFix-")
      and np.array_equal(a[0], [100, 200, 400]) and r.stdout.count("x (300, 30)") == 1)
i3 = np.load(os.path.join(f3, "testLoss-iw.npy"))
check("PFix run: the infinite width is the same at every N1, and KR approaches it as N1 grows",
      np.allclose(i3[1], i3[1, 0], rtol=1e-12) and abs(a[1, 2] - i3[1, 2]) < abs(a[1, 0] - i3[1, 0]), f"iw {i3[1, 0]:.6f}, kr {np.round(a[1], 6)}")
r = call(f"{common.replace('--maxM 2', '--maxM 0')} --N1 400 --P 300 --tag krOnly")
f4 = main.parameters(f"{common.replace('--maxM 2', '--maxM 0')} --N1 400 --P 300 --tag krOnly")["folder"]
check("--maxM 0: infinite width and KR only (the 2fkr files repeat kr)", r.returncode == 0
      and np.allclose(np.load(os.path.join(f4, "testLoss-2fkr.npy")), np.load(os.path.join(f4, "testLoss-kr.npy")))
      and abs(np.load(os.path.join(f4, "testLoss-kr.npy"))[1, 0] - a[1, 2]) < 1e-9 and abs(np.load(os.path.join(f4, "testLoss-iw.npy"))[1, 0] - i3[1, 2]) < 1e-12)
r = call(f"{common} --N1 400 --P 300 --tag krOnly")
check("a point computed with --maxM 0 is completed with the 2F-KR by the same command without it", r.returncode == 0
      and "with --maxM 0 (infinite width and KR only): recomputed" in r.stdout and "1 to compute" in r.stdout
      and np.load(os.path.join(f4, "orderParams-2fkr.npy"))[3, 0] >= 1 and abs(np.load(os.path.join(f4, "testLoss-kr.npy"))[1, 0] - a[1, 2]) < 1e-9)
b = np.load(os.path.join(folder, "testLoss-kr.npy"))
c = np.load(os.path.join(f2, "testLoss-kr.npy"))
check("the couple (200, 300) gives the same KR loss in the three runs", abs(a[1, 1] - b[1, 1]) < 1e-9 and abs(c[1, 1] - b[1, 1]) < 1e-9,
      f"{a[1, 1]:.12f} {b[1, 1]:.12f} {c[1, 1]:.12f}")

# terminal: colours, --verbose, --quiet, --log; what does not change the results is not in the recorded command
r = call(f"{common} --N1 200 --P 150 --fresh --color always --verbose")
out = r.stdout.splitlines()
blue, red, yellow = ESC + "1;34m", ESC + "1;31m", ESC + "33m"
check("--color always: blue for the line that opens a point, red for the lines that close it and the run, yellow for the results",
      r.returncode == 0 and sum(l.startswith(blue + "== N1 = 200, P = 150") for l in out) == 1
      and sum(l.startswith(red + "== N1 = 200, P = 150  finished in") for l in out) == 1 and out[-1].startswith(red + "== run finished in")
      and sum(l.startswith(yellow) and "2F-KR, m* =" in l for l in out) == 1 and all(l.endswith(ESC + "0m") for l in out if ESC in l)
      and ESC not in last_log(os.path.join(f2, "output.txt")))
check("--verbose: the steps of the search on the terminal too", "[clip] from" in r.stdout and "new unit," in r.stdout)
r = call(f"{common} --N1 200 --P 150 --fresh --quiet --log other.txt")
out = [l for l in r.stdout.splitlines() if l.strip()]
check("--quiet: only the lines that open and close a point and its results", r.returncode == 0 and "sector m =" not in r.stdout and "data:" not in r.stdout
      and sum(l.startswith("== N1 = 200, P = 150") for l in out) == 2 and sum("2F-KR, m* =" in l for l in out) == 1, f"{len(out)} lines")
check("--log: another name for the log file", "[clip] from" in open(os.path.join(f2, "other.txt")).read() and " log        : other.txt" in r.stdout)
cmds = json.load(open(os.path.join(f2, "parameters.json")))["commands"]
check("the options of the messages are not in the commands of parameters.json", len(cmds) == 2 and not any(w in c for c in cmds for w in ("--color", "--verbose", "--quiet", "--log", "other.txt")), str(len(cmds)))
r = call(f"{common} --N1 200 --P 150 --fresh --color always")       # yellow: a note on a point found in the folder
r = call(f"{common} --N1 200 --P 150 --nSamples 32 --color always")
check("yellow for the notes", sum(l.startswith(yellow + " NOTE point (200, 150)") for l in r.stdout.splitlines()) == 1)

# a point that fails: red line, traceback in the log, the run goes on with the other points and returns 1
wrapper = os.path.join(tmp, "failing_main.py")
with open(wrapper, "w") as f:
    f.write(f"import sys\nsys.path.insert(0, {os.path.abspath(ROOT)!r})\nimport main, theory_2FKR\n"
            "opt = theory_2FKR.FC_1HL_2FKR.optimize\n"
            "def bad(self, *a, **k):\n    if self.N1 == 100:\n        raise RuntimeError('made to fail')\n    return opt(self, *a, **k)\n"
            "theory_2FKR.FC_1HL_2FKR.optimize = bad\nmain.main()\n")
args = f"{common} --N1 100 200 --P 150 300 --tag fail"
r = subprocess.run([sys.executable, "-W", "ignore", wrapper] + (args + " --color always").split(), cwd=ROOT, capture_output=True, text=True)
f5 = main.parameters(args)["folder"]
out = r.stdout.splitlines()
log5 = open(os.path.join(f5, "output.txt")).read() if os.path.exists(os.path.join(f5, "output.txt")) else ""
check("a point that fails: red FAILED line with the error, exit code 1", r.returncode == 1
      and sum(l.startswith(red + "== N1 = 100, P = 150  FAILED after") and "RuntimeError: made to fail" in l for l in out) == 1
      and "1 point(s) computed, 1 FAILED [(100, 150)]" in out[-1] and out[-1].startswith(red), out[-1][:120])
check("... the traceback is in the log, the other points are computed and collected", "Traceback (most recent call last)" in log5
      and "Traceback" not in r.stdout and os.path.exists(os.path.join(f5, "points", "N1_200_P_300.json"))
      and not os.path.exists(os.path.join(f5, "points", "N1_100_P_150.json")) and np.array_equal(np.load(os.path.join(f5, "testLoss-kr.npy"))[5], [300]))
r = call(args)
check("... and the same command computes only the point that failed", r.returncode == 0 and "1 to compute, 1 point(s) already in the folder" in r.stdout
      and np.array_equal(np.load(os.path.join(f5, "testLoss-kr.npy"))[5], [150, 300]))
shutil.rmtree(tmp)
print("\n" + ("ALL MAIN TESTS PASSED" if not fails else f"FAILED: {fails}"))
