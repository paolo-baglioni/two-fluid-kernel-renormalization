#!/usr/bin/env python3
"""
run_fig3.py -- all theory curves of Figure 3: every branch (m = 0, 1, 2) followed in alpha down to its spinodal,
and the transitions where the free entropies cross.

    python run_fig3.py relu erf two0.5 two1 [--out ../figures/data-averaged/th-results]

One JSON file per case, rewritten after every solved point.
"""
import argparse
import json
import os
import time

import numpy as np
from scipy.optimize import brentq

from replica import Problem, State, single_index, two_index

grid = lambda lo, hi, step, extra: sorted(set(np.round(np.arange(lo, hi + 1e-9, step), 4)) | set(extra))

CASES = {
    # act, teacher, condensed sectors {m: starting points}, alpha grid (the HMC loads are included)
    "relu": dict(act="relu", teacher=single_index("relu"), alphas=grid(0.5, 4.0, 0.25, [1.5, 2.1]),
                 sectors={1: [dict(c=0.7)]}),
    "erf": dict(act="erf", teacher=single_index("erf"), alphas=grid(2.0, 6.0, 0.25, []),
                sectors={1: [dict(c=0.8)]}),
    "two0.5": dict(act="erf", teacher=two_index(0.5), alphas=grid(3.0, 14.0, 0.5, []),
                   sectors={1: [dict(directions=[[1, 0]], c=0.8), dict(directions=[[0, 1]], c=0.5),
                                dict(directions=[[2, 1]], c=0.9)],
                            2: [dict(directions=[[1, 0], [0, 1]], c=[0.85, 0.4])]}),
    "two1": dict(act="erf", teacher=two_index(1.0), alphas=grid(3.0, 10.0, 0.5, [4.6, 4.8]),
                 sectors={1: [dict(directions=[[1, 0]], c=0.8), dict(directions=[[1, 1]], c=1.1)],
                          2: [dict(directions=[[1, 0], [0, 1]], c=[0.75, 0.75])]}),
}


def problem(case, m, alpha):
    return Problem(case["act"], case["teacher"], m, float(alpha))


def record(p, st, info, label):
    return dict(alpha=p.alpha, m=p.m, label=label, Phi=p.free_entropy(st), testLoss=p.test_loss(st),
                units=p.unit_observables(st), state=st.to_dict(), **info)


TOL = 1e-9    # largest change of any variable in one step of the fixed-point map


def solve(case, m, alpha, start):
    p = problem(case, m, alpha)
    st, info = p.solve(start, tol=TOL, max_iter=1500)
    if not info["converged"]:                      # slower, plain damping
        st, info = p.solve(st, tol=TOL, max_iter=1500, damping=0.35, memory=4)
    return p, st, info


N_UNITS = 250    # smallest width sampled with HMC: sets the size of a bulk readout in the cut below


def alive(st, l1=1.0):
    """Every unit of sector m must stand out of the bulk: the posterior second moment of a bulk readout v is
    Q / l1 and c = v / sqrt(N), so a unit counts as condensed if |c| > 3 sqrt(Q / (l1 N))."""
    return len(st.c) == 0 or np.min(np.abs(st.c)) > 3.0 * np.sqrt(st.Q / (l1 * N_UNITS))


def run_case(name, out):
    case = CASES[name]
    path = os.path.join(out, f"{name}.json")
    res = dict(case=name, points=[], transitions={}, notes=[])

    def dump():
        with open(path + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(path + ".tmp", path)

    branches = {}
    # m = 0: kernel renormalization
    st = None
    for a in case["alphas"]:
        p0 = problem(case, 0, a)
        p, st, info = solve(case, 0, a, st or p0.initial())
        res["points"].append(record(p, st, info, "m0"))
        branches.setdefault("m0", {})[a] = st
    dump()
    print(f"[{name}] m=0 done", flush=True)

    # condensed sectors: solve at the largest load, then continue downwards to the spinodal
    for m, starts in case["sectors"].items():
        top = case["alphas"][-1]
        found = []
        for i, kw in enumerate(starts):
            p = problem(case, m, top)
            p, st, info = solve(case, m, top, p.initial(**kw))
            ok = info["converged"] and alive(st)
            phi = p.free_entropy(st)
            msg = f"start {i} of m={m} at alpha={top}: converged={info['converged']} Phi={phi:.6f} c={np.round(st.c, 4).tolist()} M={np.round(st.M[1:], 3).tolist()}"
            print(f"[{name}] {msg}", flush=True)
            res["notes"].append(msg)
            if ok and not any(abs(phi - f[0]) < 1e-4 for f in found):
                found.append((phi, i, p, st, info))
        if not found:
            continue
        phi, i, p, st, info = max(found, key=lambda f: f[0])
        label = f"m{m}"
        res["points"].append(record(p, st, info, label))
        branches.setdefault(label, {})[top] = st
        prev, prev_a, before = st, top, None
        for a in reversed(case["alphas"][:-1]):
            t = time.time()
            guess = prev
            if before is not None:                         # linear extrapolation of the branch
                x = prev.vector() + (prev.vector() - before[0].vector()) * (a - prev_a) / (prev_a - before[1])
                guess = prev.from_vector(x)
            p, st, info = solve(case, m, a, guess)
            if not (info["converged"] and alive(st)):
                p, st, info = solve(case, m, a, prev)
            if not (info["converged"] and alive(st)):
                res["notes"].append(f"m={m}: branch lost between alpha={a} and {prev_a} (converged={info['converged']}, c={np.round(st.c, 3).tolist()})")
                break
            res["points"].append(record(p, st, info, label))
            branches[label][a] = st
            before, prev, prev_a = (prev, prev_a), st, a
            dump()
            print(f"[{name}] m={m} alpha={a} c={np.round(st.c, 4).tolist()} Phi={res['points'][-1]['Phi']:.6f} loss={res['points'][-1]['testLoss']:.5f} [{time.time() - t:.0f}s]", flush=True)
        # refine the spinodal by bisection between the last solved load and the first lost one
        below = [a for a in case["alphas"] if a < prev_a]
        if below:
            lo, hi, good = below[-1], prev_a, prev
            for _ in range(4):
                mid = round(0.5 * (lo + hi), 4)
                p, st, info = solve(case, m, mid, good)
                if info["converged"] and alive(st):
                    hi, good = mid, st
                    res["points"].append(record(p, st, info, label))
                    branches[label][mid] = st
                else:
                    lo = mid
            res["transitions"][f"spinodal_m{m}"] = [lo, hi]
        dump()

    find_transitions(name, res)
    dump()
    print(f"[{name}] done: {res['transitions']}", flush=True)


def find_transitions(name, res):
    """Crossings of the free entropies, from the solved points of every branch."""
    case = CASES[name]
    branches, table = {}, {}
    for r in res["points"]:
        branches.setdefault(r["label"], {})[r["alpha"]] = State.from_dict(r["state"])
        table[r["label"], r["alpha"]] = r["Phi"]

    def phi_at(label, a):
        if (label, a) not in table:
            near = min(branches[label], key=lambda x: abs(x - a))
            p, st, info = solve(case, int(label[1]), a, branches[label][near])
            if not (info["converged"] and alive(st)):
                raise RuntimeError(f"{label} not available at {a}")
            table[label, a] = p.free_entropy(st)
        return table[label, a]

    labels = sorted(branches)
    for i, lo_l in enumerate(labels):
        for hi_l in labels[i + 1:]:
            # every load of either branch inside the range where both exist (spinodal points of one are included)
            start = max(min(branches[lo_l]), min(branches[hi_l]))
            end = min(max(branches[lo_l]), max(branches[hi_l]))
            loads = sorted(a for a in set(branches[lo_l]) | set(branches[hi_l]) if start <= a <= end)
            diff = []
            for a in loads:
                try:
                    diff.append((a, phi_at(hi_l, a) - phi_at(lo_l, a)))
                except RuntimeError as e:
                    res["notes"].append(str(e))
            for (a0, d0), (a1, d1) in zip(diff, diff[1:]):
                if d0 < 0 <= d1:
                    try:
                        ac = brentq(lambda a: phi_at(hi_l, a) - phi_at(lo_l, a), a0, a1, xtol=2e-3)
                        res["transitions"][f"{lo_l}->{hi_l}"] = float(ac)
                        print(f"[{name}] transition {lo_l} -> {hi_l} at alpha = {ac:.3f}", flush=True)
                    except RuntimeError as e:
                        res["notes"].append(str(e))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="+", choices=list(CASES))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "data-averaged", "th-results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for c in args.cases:
        run_case(c, args.out)
