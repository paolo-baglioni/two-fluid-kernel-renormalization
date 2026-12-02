"""paper_tables.py -- one MNIST point of Tables S1-S2 of the Supplemental Material (drafts of 2026-12-01), computed
with theory_2FKR.py on the data convention of the drafts, which is NOT the one of data.py:

    drafts  : the images of the pair in MNIST order, the first P of them, x -> (x/255 - 0.1307) / 0.3081,
              all the test images of the pair (1991 for 4 vs 9, 2115 for 0 vs 1)
    data.py : random subset of deepbays (dataSeed), mean / std of the training subset, Pt test images

(the constants 0.1307 / 0.3081 are inferred: with them KR reproduces the 16 KR entries of Table S2 at P <= 4000 to
the four digits printed; the mean / std of the pair or of the subset do not).

    python tests/paper_tables.py a b act P [key=value ...]        e.g.  python tests/paper_tables.py 4 9 erf 2000
                                                                        python tests/paper_tables.py 4 9 relu 500 thr=0.0
key=value are arguments of FC_1HL_2FKR (seed=1, thr=0.0, nJoint=6, ...).  DATA_DIR: folder with MNIST (default ../../data).
N1 = 1000, T = 0.05, l0 = l1 = 1.  Prints every sector, the bulk readouts of Eqs. (S14)-(S15) and the paper's entry.
The paper's numbers were obtained with its own search of the directions: with relu the code finds higher maxima
(README-validation.md, Sec. 9), so there the sectors and m* need not coincide with the table.
"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
import numpy as np
import torchvision
from theory_2FKR import FC_1HL_2FKR

# Table S2: (KR test, 2F-KR test, m*, Q_KR, Q_2FKR);  Table S1 (4 vs 9, erf): sigma_v (KR, 2F-KR)
S2 = {("49", "erf"): {500: (0.2585, 0.2585, 0, 1.18, 1.18), 1000: (0.2065, 0.1714, 1, 1.30, 0.96), 2000: (0.1622, 0.1360, 1, 1.53, 0.84),
                      4000: (0.1198, 0.1018, 2, 1.90, 0.89), 11791: (0.0882, 0.0666, 7, 2.44, 0.76)},
      ("49", "relu"): {500: (0.2467, 0.2467, 0, 1.22, 1.22), 1000: (0.1927, 0.1927, 0, 1.34, 1.34), 2000: (0.1503, 0.1353, 3, 1.51, 1.14),
                       4000: (0.1151, 0.1023, 4, 1.75, 1.11), 11791: (0.0876, 0.0682, 5, 2.10, 0.78)},
      ("01", "erf"): {500: (0.0537, 0.0537, 0, 0.89, 0.89), 1000: (0.0386, 0.0386, 0, 0.82, 0.82), 2000: (0.0279, 0.0249, 2, 0.74, 0.69),
                      4000: (0.0199, 0.0148, 3, 0.66, 0.50), 12665: (0.0119, 0.0064, 2, 0.54, 0.23)},
      ("01", "relu"): {500: (0.0550, 0.0550, 0, 0.92, 0.92), 1000: (0.0396, 0.0396, 0, 0.85, 0.85), 2000: (0.0284, 0.0284, 0, 0.76, 0.76),
                       4000: (0.0199, 0.0177, 1, 0.67, 0.56), 12665: (0.0117, 0.0084, 2, 0.51, 0.31)}}
S1 = {1000: (0.74, 0.50), 2000: (0.93, 0.51), 4000: (1.16, 0.65), 11791: (1.43, 0.70)}

a, b, act, P = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
kw = {}
for s in sys.argv[5:]:
    k, v = s.split("=")
    kw[k] = float(v) if "." in v else int(v)
root = os.environ.get("DATA_DIR", os.path.join(here, "..", "..", "data"))
tr = torchvision.datasets.MNIST(root=root, train=True, download=True)
te = torchvision.datasets.MNIST(root=root, train=False, download=True)
xtr, ytr = tr.data.numpy().reshape(60000, -1).astype(np.float64) / 255., tr.targets.numpy()
xte, yte = te.data.numpy().reshape(10000, -1).astype(np.float64) / 255., te.targets.numpy()
mtr, mte = (ytr == a) | (ytr == b), (yte == a) | (yte == b)
X, Y = (xtr[mtr][:P] - 0.1307) / 0.3081, np.where(ytr[mtr][:P] == min(a, b), -1., 1.)
Xt, Yt = (xte[mte] - 0.1307) / 0.3081, np.where(yte[mte] == min(a, b), -1., 1.)
print(f"MNIST {a} vs {b}, {act}: P = {len(X)} (first rows of the pair), {len(Xt)} test images, {kw}", flush=True)

N1 = 1000
gp = FC_1HL_2FKR(N1, 0.05, act=act, **kw)
gp.preprocess(X, Y); gp.computeTestsetKernels(Xt); gp.optimize()


print("\n  m       F(m)     Q_m    test loss   |u_a| (prior standard deviations)")
for m in range(len(gp.sectors)):
    gp.predict(Xt, sector=m)
    s = gp.sectors[m][gp.closure]
    print(f"  {m}  {gp.F[m]:9.3f}  {s['Q']:.4f}   {gp.averageLoss(Yt)[0]:.4f}     {np.round(np.abs(s['u']), 1)}")
gp.predict(Xt)
mix = gp.averageLoss(Yt)[0]
gp.predict(Xt, sector="kr")
kr = gp.averageLoss(Yt)[0]
b0 = gp.bulk_readouts(gp.optQ_KR)
sv0, res, svm = b0["sigma_v"], 1 / gp.optQ_KR - (1 + b0["M"] - b0["s2"]), gp.sectors[gp.mStar][gp.closure]["bulk"]["sigma_v"]
ranks = (20, 100, 300, 600)
print(f"\n here : KR {kr:.4f}   2F-KR {mix:.4f} (m* = {gp.mStar})   Q: {gp.optQ_KR:.3f} -> {gp.optQ:.3f}")
p = S2.get((f"{min(a, b)}{max(a, b)}", act), {}).get(P)
if p:
    print(f" paper: KR {p[0]:.4f}   2F-KR {p[1]:.4f} (m* = {p[2]})   Q: {p[3]:.2f} -> {p[4]:.2f}      (Table S2)")
print(f"\n bulk readouts (S15): sigma_v = {sv0:.3f} (KR), {svm:.3f} (2F-KR);  1/Q - (1 + M - s^2) = {res:.1e} at the KR saddle")
if (a, b, act) == (4, 9, "erf") and P in S1:
    print(f" paper              : sigma_v = {S1[P][0]:.2f} (KR), {S1[P][1]:.2f} (2F-KR)      (Table S1)")
print(" |vbar| sqrt(l1) at bulk ranks 20, 100, 300, 600 (2F-KR / KR): "
      + ",  ".join(f"{a_:.2f} / {b_:.2f}" for a_, b_ in zip(gp.readout_spectrum("mStar", ranks)["bulk"], gp.readout_spectrum("kr", ranks)["bulk"])))
