"""Post-hoc check of first box candidates under row scaling. No solver calls."""
import csv
import hashlib
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "Revision_27_HiGHS_Pilot"
WITNESS = (35, 46) + (41,) * 10
GRID = 2**30


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify_hash(path, digest):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, path.name)


def inspect(data, certificate):
    A, b, c, l, u = (data[key] for key in "Abclu")
    check(A.shape == (12, len(c)) and np.all((A == 0) | (A == 1))
          and np.all(A.sum(axis=0) == 1), "expected unit partition rows")
    check(np.all(l == 0) and np.all(u == 1) and np.all(c > 0)
          and np.all(np.isfinite(c)), "expected unit box and positive profits")
    k = [int(x) for x in A.sum(axis=1)]
    q = [int(x) for x in b]
    check(np.array_equal(q, b) and all(0 < 2*r == n for r, n in zip(q, k)),
          "expected integral half quotas")
    groups = [sorted((Q(float(x)) for x in c[row == 1]), reverse=True) for row in A]
    delta = sum(map(sum, groups))
    L = [g[r] for g, r in zip(groups, q)]
    U = [g[r-1] for g, r in zip(groups, q)]
    low = sum(n*x for n, x in zip(k, L))
    high = sum(n*x for n, x in zip(k, U))
    open_rows = all(lo < hi for lo, hi in zip(L, U))
    possible = open_rows and low <= delta < high
    strict = possible and low < delta
    optimum = sum(sum(g[:r]) for g, r in zip(groups, q))

    def candidate(p):
        # p is in the original row coordinates. Ties select the lower bound.
        check(sum(n*x for n, x in zip(k, p)) == delta, "support hyperplane")
        counts = [sum(y > x for y in g) for g, x in zip(groups, p)]
        error = max(abs(j-r) for j, r in zip(counts, q))
        intervals = all(lo <= x < hi for lo, x, hi in zip(L, p, U))
        check(intervals == (error == 0), "interval and direct quota tests differ")
        margin = min(min(x-lo, hi-x) for lo, x, hi in zip(L, p, U))
        if intervals:
            value = sum(sum(y for y in g if y > x) for g, x in zip(groups, p))
            bound = sum(r*x + sum(max(0, y-x) for y in g)
                        for g, r, x in zip(groups, q, p))
            check(possible and value == bound == optimum, "optimality check")
        return intervals, error, margin

    if possible:
        t = (delta-low)/(high-low)
        p = [lo + t*(hi-lo) for lo, hi in zip(L, U)]
        yes, _, margin = candidate(p)
        check(yes and (margin > 0) == strict, "interpolation witness")

    result = dict(n=len(c), low=low, delta=delta, high=high,
                  any_transform_feasible=int(possible), any_transform_strict=int(strict))
    for name, s in [("original", (1,)*12), ("witness", WITNESS)]:
        den = sum((n*a)**2 for n, a in zip(k, s))
        p = [delta * a*a*n / den for n, a in zip(k, s)]
        feasible, error, margin = candidate(p)

        # Repeat the pilot's binary64 formula and actual dyadic exit check.
        S = np.asarray(s, dtype=float)
        M, rhs = S[:, None]*A, S*b
        h = M @ (u-l)
        pi = ((c @ (u-l))/(h @ h))*h
        v = np.where(c - M.T @ pi > 0, u, l)
        check(all(int(v[j]) == int(Q(float(c[j])) > p[i])
                  for i, j in zip(*A.nonzero())), "floating candidate differs")
        proof = certificate(M, rhs, c, l, u, pi, v)
        check((proof is not None) == feasible, "dyadic exit vs. exact feasibility")
        if proof is not None:
            # Round in transformed coordinates, then map back to the original rows.
            rounded = [Q(round(GRID*x/a), GRID) for a, x in zip(s, p)]
            check(rounded == [Q(float(x)) for x in proof], "dyadic rounding")
            for g, x, a, z in zip(groups, p, s, rounded):
                check(all((y >= a*z if y > x else y <= a*z) for y in g),
                      "exact dyadic optimality signs")
        result.update({name+"_feasible": int(feasible), name+"_max_quota_error": error,
                       name+"_min_margin": margin, name+"_dyadic_exit": int(proof is not None)})
    # Exact ratios retain all stored binary64 profit bits in the three interval sums.
    for key in ("low", "delta", "high"):
        result[key+"_exact"] = str(result[key])
    return {key: format(float(x), ".12f") if isinstance(x, Q) else x
            for key, x in result.items()}


def main():
    plan = json.loads((PILOT / "protocol.json").read_text())
    source = "experiments/persistent_v3/vertex_test.py"
    verify_hash(PILOT / source, plan["source_sha256"][source])
    sys.dont_write_bytecode = True
    sys.path.insert(0, str((PILOT / source).parent))
    from vertex_test import certificate

    rows = []
    check(len(plan["cases"]) == 8, "expected eight pilot instances")
    for name, info in plan["cases"].items():
        path = PILOT / "inputs" / (name + ".npz")
        verify_hash(path, info["sha256"])
        with np.load(path, allow_pickle=False) as data:
            rows.append(dict(case=name, **inspect(data, certificate)))
    with (ROOT / "per_input.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for key in ("original_feasible", "witness_feasible", "any_transform_strict"):
        print(key, sum(row[key] for row in rows), "/", len(rows))


if __name__ == "__main__":
    main()
