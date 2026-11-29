"""Exact, reference-free algebraic postprocessing; no LP solver dependencies."""
from __future__ import annotations

import ast
from fractions import Fraction as Q
import hashlib
import json
import math
from pathlib import Path
import struct
import zipfile

TOL = Q(1, 10_000_000)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def rational(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite numerical input")
    return Q(value)


def read_npz(path):
    """Read only numeric f8 NPY arrays; no pickle or external numerical library."""
    answer = {}
    with zipfile.ZipFile(path) as z:
        for key in ("A", "b", "c", "l", "u"):
            raw = z.read(key + ".npy")
            if raw[:6] != b"\x93NUMPY":
                raise ValueError("not an NPY array")
            major = raw[6]
            if major == 1:
                length = struct.unpack("<H", raw[8:10])[0]
                start = 10
            elif major in (2, 3):
                length = struct.unpack("<I", raw[8:12])[0]
                start = 12
            else:
                raise ValueError("unsupported NPY version")
            header = ast.literal_eval(raw[start:start + length].decode("utf-8"))
            shape = header["shape"]
            descr = header["descr"]
            if descr not in ("<f8", ">f8", "=f8"):
                raise ValueError("expected binary64 arrays, got " + str(descr))
            count = math.prod(shape)
            endian = ">" if descr == ">f8" else "<"
            values = list(struct.unpack(endian + "d" * count, raw[start + length:]))
            values = [rational(x) for x in values]
            if len(shape) == 1:
                answer[key] = values
            elif len(shape) == 2:
                m, n = shape
                answer[key] = [[values[j * m + i] if header["fortran_order"]
                                else values[i * n + j] for j in range(n)] for i in range(m)]
            else:
                raise ValueError("unexpected array rank")
    A, b, c, l, u = (answer[k] for k in ("A", "b", "c", "l", "u"))
    if len(A) != len(b) or any(len(row) != len(c) for row in A):
        raise ValueError("inconsistent matrix dimensions")
    if len(l) != len(c) or len(u) != len(c) or any(a > b for a, b in zip(l, u)):
        raise ValueError("invalid finite box")
    return A, b, c, l, u


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), Q(0))


def rref_system(A, b, n=None):
    """RREF with variable columns only; retain a row-combination witness."""
    m = len(A)
    n = len(A[0]) if m else (0 if n is None else n)
    R = [[rational(v) for v in row] + [rational(rhs)] for row, rhs in zip(A, b)]
    T = [[Q(i == j) for j in range(m)] for i in range(m)]
    pivots = []
    r = 0
    for col in range(n):
        pivot = next((i for i in range(r, m) if R[i][col]), None)
        if pivot is None:
            continue
        R[r], R[pivot] = R[pivot], R[r]
        T[r], T[pivot] = T[pivot], T[r]
        divisor = R[r][col]
        R[r] = [v / divisor for v in R[r]]
        T[r] = [v / divisor for v in T[r]]
        for i in range(m):
            if i != r and R[i][col]:
                factor = R[i][col]
                R[i] = [a - factor * z for a, z in zip(R[i], R[r])]
                T[i] = [a - factor * z for a, z in zip(T[i], T[r])]
        pivots.append(col)
        r += 1
        if r == m:
            break
    inconsistent = any(not any(row[:n]) and row[n] != 0 for row in R)
    return {"C": [row[:n] for row in R[:r]], "d": [row[n] for row in R[:r]],
            "T": T[:r], "pivots": pivots, "rank": r,
            "inconsistent": inconsistent, "variables": n}


def solve_with_free(A, b, free_values):
    system = rref_system(A, b, n=len(free_values))
    if system["inconsistent"]:
        return None, system
    x = list(free_values)
    free = [j for j in range(len(x)) if j not in system["pivots"]]
    for row, rhs, pivot in zip(system["C"], system["d"], system["pivots"]):
        x[pivot] = rhs - sum((row[j] * x[j] for j in free), Q(0))
    return x, system


def feasibility(data, x):
    A, b, c, l, u = data
    eq = max((abs(dot(row, x) - rhs) for row, rhs in zip(A, b)), default=Q(0))
    box = max([Q(0)] + [a - z for a, z in zip(l, x)] + [z - a for a, z in zip(u, x)])
    return {"feasible": eq == 0 and box == 0,
            "max_equality_residual": str(eq), "max_bound_violation": str(box)}


def prepare_primal(data, canonical, raw):
    """No objective coefficients are used to construct or select the point."""
    A, b, _c, l, u = data
    attempts = []
    check = feasibility(data, raw)
    attempts.append({"source": "unchanged", **check})
    if check["feasible"]:
        return raw, "unchanged", attempts
    clipped = [max(lo, min(hi, z)) for lo, hi, z in zip(l, u, raw)]
    C, d = canonical["C"], canonical["d"]
    active = []
    for j, (lo, hi, z) in enumerate(zip(l, u, raw)):
        threshold = TOL * max(Q(1), abs(lo), abs(hi))
        dl, du = abs(z - lo), abs(z - hi)
        if min(dl, du) <= threshold:
            active.append((j, lo if dl <= du else hi))
    augmented = C + [[Q(i == j) for i in range(len(raw))] for j, _ in active]
    augmented_rhs = d + [v for _, v in active]
    for name, matrix, rhs in (("near_bound_affine_repair", augmented, augmented_rhs),
                               ("equality_only_repair", C, d)):
        x, system = solve_with_free(matrix, rhs, clipped)
        record = {"source": name, "fixed_bound_indices": [j for j, _ in active]
                  if name == "near_bound_affine_repair" else [],
                  "inconsistent": system["inconsistent"]}
        if x is not None:
            record.update(feasibility(data, x))
        attempts.append(record)
        if x is not None and record["feasible"]:
            return x, name, attempts
    return None, None, attempts


def dual_box_bound(data, pi):
    A, b, c, l, u = data
    reduced = [c[j] - sum((A[i][j] * pi[i] for i in range(len(b))), Q(0))
               for j in range(len(c))]
    upper = dot(pi, b) + sum((max(lo * z, hi * z) for lo, hi, z in zip(l, u, reduced)), Q(0))
    return upper, reduced


def dual_candidates(data, canonical, x, saved):
    A, b, c, l, u = data
    candidates, omissions = [], []
    if saved.get("returned_dual") is not None:
        try:
            pi = list(map(rational, saved["returned_dual"]))
            if len(pi) != len(b):
                raise ValueError("wrong dual dimension")
            candidates.append(("returned_master_dual", pi))
        except (ValueError, TypeError) as exc:
            omissions.append({"source": "returned_master_dual", "reason": str(exc)})
    if saved.get("projection_residual") is not None:
        try:
            residual = list(map(rational, saved["projection_residual"]))
            if len(residual) != len(b) + 1 or residual[-1] >= 0:
                raise ValueError("residual requires dimension m+1 and negative last component")
            candidates.append(("returned_projection_ratio", [-z / residual[-1] for z in residual[:-1]]))
        except (ValueError, TypeError) as exc:
            omissions.append({"source": "returned_projection_ratio", "reason": str(exc)})
    interior = [j for j, z in enumerate(x) if l[j] < z < u[j]]
    C, T, rank = canonical["C"], canonical["T"], canonical["rank"]
    matrix = [[C[i][j] for i in range(rank)] for j in interior]
    lam, stationarity = solve_with_free(matrix, [c[j] for j in interior], [Q(0)] * rank)
    if lam is not None:
        pi = [sum((T[i][j] * lam[i] for i in range(rank)), Q(0)) for j in range(len(b))]
        candidates.append(("canonical_interior_stationarity", pi))
    else:
        omissions.append({"source": "canonical_interior_stationarity", "reason": "inconsistent interior stationarity equations"})
    candidates.append(("zero_multiplier", [Q(0)] * len(b)))
    details = []
    for source, pi in candidates:
        upper, reduced = dual_box_bound(data, pi)
        details.append({"source": source, "pi": [str(v) for v in pi],
                        "upper": str(upper), "reduced_costs": [str(v) for v in reduced]})
    best = min(details, key=lambda q: Q(q["upper"]))
    return best, details, omissions, {"interior_indices": interior,
                                    "equation_rank": stationarity["rank"],
                                    "free_multiplier_rule": "zero"}


def certify(data, canonical, saved):
    result = {"original_solver_status": saved["solver_status"], "method": saved["method"]}
    if canonical["inconsistent"]:
        return {**result, "outcome": "inconsistent_equalities", "certificate": None}
    if saved.get("x") is None:
        return {**result, "outcome": "missing_candidate", "certificate": None}
    try:
        raw = list(map(rational, saved["x"]))
        if len(raw) != len(data[2]):
            raise ValueError("wrong primal dimension")
    except (ValueError, TypeError) as exc:
        return {**result, "outcome": "invalid_candidate", "error": str(exc), "certificate": None}
    raw_check = feasibility(data, raw)
    result.update(original_exact_feasibility=raw_check,
                  original_objective=str(dot(data[2], raw)))
    x, source, attempts = prepare_primal(data, canonical, raw)
    result["primal_attempts"] = attempts
    if x is None:
        return {**result, "outcome": "repair_failed", "certificate": None}
    best, duals, omissions, stationarity = dual_candidates(data, canonical, x, saved)
    lower, upper = dot(data[2], x), Q(best["upper"])
    gap = upper - lower
    if gap < 0:
        raise AssertionError("negative exact certificate gap")
    threshold = TOL * (1 + abs(lower))
    quality = "exact_optimum" if gap == 0 else "bounded_gap" if gap <= threshold else "feasible_gap_open"
    cert = {"x": [str(v) for v in x], "pi": best["pi"], "lower": str(lower),
            "upper": str(upper), "gap": str(gap), "acceptance_gap": str(threshold),
            "quality": quality, "exact_primal_feasibility": feasibility(data, x),
            "dual_source": best["source"]}
    return {**result, "outcome": quality, "primal_source": source,
            "changed_coordinates": sum(a != b for a, b in zip(raw, x)),
            "max_absolute_primal_change": str(max((abs(a-b) for a,b in zip(raw,x)), default=Q(0))),
            "certificate": cert, "dual_candidates": duals,
            "dual_omissions": omissions, "stationarity_recovery": stationarity}


def canonical_record(canonical):
    return {k: [[str(z) for z in row] for row in v] if k in ("C", "T") else
            [str(z) for z in v] if k == "d" else v for k, v in canonical.items()}
