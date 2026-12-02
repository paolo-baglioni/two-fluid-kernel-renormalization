"""run_point.py -- one (N1, P) point with the class used directly (debug):  python run_point.py task a b act P [closure] [s]"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from data import make_data
from theory_2FKR import FC_1HL_2FKR
task, la, lb, act, P = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
closure = sys.argv[6].split(",") if len(sys.argv) > 6 else ["clip"]
s = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
N1 = int(os.environ.get("N1", 1000)); Pt = int(os.environ.get("PT", 3000)); N0 = 784 if task != "cifar" else 3072
x, y, xt, yt = make_data(task, N0, N1, act, P, Pt, labels=(la, lb), dataDir=os.environ.get("DATA_DIR", "../../data"))
print(x.shape, xt.shape, y.mean(), flush=True)
gp = FC_1HL_2FKR(N1, 0.05 / s, 1.0, s, act=act, closure=closure, maxM=int(os.environ.get("MAXM", 12)), patience=int(os.environ.get("PATIENCE", 2)))
t0 = time.time()
gp.preprocess(x, y); gp.computeTestsetKernels(xt); gp.optimize()
print(f"total {time.time()-t0:.0f}s")
for c in gp.closures:
    gp.set_closure(c)
    print(f"--- closure {c}: m* = {gp.mStar}, pi = {np.round(gp.pi, 3)}")
    for m in range(len(gp.sectors)):
        gp.predict(x, sector=m); tr = gp.averageLoss(y); gp.predict(xt, sector=m); te = gp.averageLoss(yt)
        print(f"  m = {m}: Q = {gp.sectors[m][c]['Q']:.4f}  F = {gp.F[m]:9.3f}  train {np.round(tr, 4)}  test {np.round(te, 4)}")
    gp.predict(xt); print(f"  2F-KR (mixture): test {np.round(gp.averageLoss(yt), 4)}")
