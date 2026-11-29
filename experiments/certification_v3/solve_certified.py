#!/usr/bin/env python3
"""Solve a finite binary64 box LP and independently verify an exact certificate.

Input NPZ keys: A (m,n), b (m,), c/l/u (n,), all finite float64 arrays.
The problem is max c^T x subject to A x=b and l<=x<=u. No optimum,
reference solver value, or supplied row transformation is accepted.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

sys.dont_write_bytecode = True
import certifier as C
import normalized_runner as NR
from validate import verify_original_input_certificate

METHODS = {"H": "guarded_hybrid", "D": "pure_dual", "N": "lp_newton"}
HERE = Path(__file__).resolve().parent


def equality_inconsistency_witness(A, b):
    """Recover and directly check y^T A=0, y^T b=1; no optimization."""
    m = len(b)
    n = len(A[0]) if A else 0
    equations = [[A[i][j] for i in range(m)] for j in range(n)] + [list(b)]
    y, _ = C.solve_with_free(equations, [C.Q(0)] * n + [C.Q(1)], [C.Q(0)] * m)
    if y is None:
        return None
    zero = [sum((y[i] * A[i][j] for i in range(m)), C.Q(0)) for j in range(n)]
    contradiction = sum((y[i] * b[i] for i in range(m)), C.Q(0))
    if any(z != 0 for z in zero) or contradiction != 1:
        return None
    return {"kind": "exact_equality_inconsistency", "y": [str(z) for z in y],
            "y_transpose_A": [str(z) for z in zero], "y_transpose_b": str(contradiction),
            "independently_checked_against_original_equalities": True}


def source_hashes():
    return {name: C.sha(HERE / name) for name in
            ("solve_certified.py", "certifier.py", "normalized_runner.py", "validate.py")}


def solve(path, method, wall_limit):
    result = {"problem": "max c^T x, A x=b, l<=x<=u", "input_name": path.name,
              "original_input_sha256": C.sha(path), "method": METHODS[method],
              "solver_wall_limit_s": wall_limit,
              "wall_limit_scope": "practical solver-call limit; no mathematical complexity claim",
              "known_reference_or_supplied_transform_used": False,
              "accepted_exact": False, "accepted_original_solver_point": False,
              "certified_equality_infeasible": False, "verified_feasible": False,
              "source_sha256": source_hashes()}
    original = C.read_npz(path)
    A, b, c, l, u = original
    result["shape"] = {"m": len(b), "n": len(c)}
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    canonical = C.rref_system(A, b, n=len(c))
    result["normalization"] = {"kind": "generic_exact_rref_of_A_b", "original_rows": len(b),
                               "independent_rows": canonical["rank"],
                               "pivot_columns": canonical["pivots"],
                               "inconsistent_equalities": canonical["inconsistent"]}
    if canonical["inconsistent"]:
        witness = equality_inconsistency_witness(A, b)
        result.update(result_kind="certified_equality_infeasibility" if witness else "uncertified_preprocessing_failure",
                      certified_equality_infeasible=witness is not None,
                      infeasibility_certificate=witness, raw_solver=None, postsolve=None)
        result["preprocessing_wall_s_diagnostic_only"] = time.perf_counter()-start_wall
        result["preprocessing_cpu_s_diagnostic_only"] = time.process_time()-start_cpu
        return result
    # Loading the frozen implementation does not load stored experiment data.
    # Import cost is recorded separately from algebra and the solver call.
    rref_wall, rref_cpu = time.perf_counter()-start_wall, time.process_time()-start_cpu
    import_start = time.perf_counter()
    driver = NR.import_driver()
    result["implementation_import_wall_s_diagnostic_only"] = time.perf_counter()-import_start
    result["frozen_solver_source_sha256"] = driver.source_hashes()
    result["environment"] = {"python": sys.version, "numpy": driver.np.__version__,
                             "scipy": driver.B.scipy.__version__, "solver_blas_threads": 1}
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    rational_arrays = (canonical["C"], canonical["d"], c, l, u)
    arrays = None
    try:
        arrays = tuple(driver.np.array([[float(z) for z in row] for row in a] if i == 0
                         else [float(z) for z in a], dtype=float) for i,a in enumerate(rational_arrays))
        arrays = (arrays[0].reshape((canonical["rank"], len(c))),) + arrays[1:]
        if not all(driver.np.all(driver.np.isfinite(a)) for a in arrays):
            raise ValueError("nonfinite binary64 conversion after exact RREF")
        roundtrip = all(C.Q(float(value)) == exact
                        for array, rational in zip(arrays, rational_arrays)
                        for value, exact in zip(array.flat,
                            [z for row in rational for z in row] if array.ndim == 2 else rational))
        result["normalization"]["binary64_roundtrip_exact"] = bool(roundtrip)
    except (OverflowError, ValueError) as exc:
        result.update(result_kind="uncertified_preprocessing_failure", preprocessing_error=str(exc),
                      raw_solver=None, postsolve=None)
        result["preprocessing_wall_s_diagnostic_only"] = rref_wall + time.perf_counter()-start_wall
        result["preprocessing_cpu_s_diagnostic_only"] = rref_cpu + time.process_time()-start_cpu
        return result
    result["preprocessing_wall_s_diagnostic_only"] = rref_wall + time.perf_counter()-start_wall
    result["preprocessing_cpu_s_diagnostic_only"] = rref_cpu + time.process_time()-start_cpu
    # A separate temporary advisory lock makes concurrent CLI invocations serial
    # without creating a lock file in the immutable release/input directories.
    lock_path = Path(tempfile.gettempdir()) / ("lp_feasible_certified_" + str(os.getuid()) + ".lock")
    previous_limit = NR.LIMIT
    with lock_path.open("a") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        NR.LIMIT = wall_limit  # Runtime parameter only; no frozen source edits.
        try:
            raw = NR.fresh_candidate(driver, arrays, METHODS[method])
        finally:
            NR.LIMIT = previous_limit
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    if raw.get("error") == "10-second diagnostic solver wall limit" and wall_limit != 10.0:
        raw["error_from_frozen_wrapper"] = raw["error"]
        raw["error"] = f"{wall_limit:g}-second diagnostic solver wall limit"
    result["raw_solver"] = raw
    # A restricted-master equality dual has rank(A) row components followed
    # by its convexity multiplier. Only the row components are mapped back.
    # Any resulting original-row multiplier gives a valid exact box upper
    # bound; optimality is accepted only after the independent original-input
    # check below. This introduces no optimization or reference value.
    mapped_dual = None
    result["returned_dual_mapping"] = {"available": False}
    supplied_dual = raw.get("last_normalized_master_dual")
    if supplied_dual is not None:
        try:
            rank = canonical["rank"]
            if len(supplied_dual) != rank + 1:
                raise ValueError("normalized master dual must include rank row multipliers plus convexity")
            normalized_pi = list(map(C.rational, supplied_dual[:rank]))
            mapped_dual = [sum((canonical["T"][i][j] * normalized_pi[i] for i in range(rank)), C.Q(0))
                           for j in range(len(b))]
            result["returned_dual_mapping"] = {"available": True,
                "source": "raw_solver.last_normalized_master_dual row components",
                "rule": "pi_original = T^T pi_normalized, where C=T A from exact RREF",
                "normalized_row_pi": [str(z) for z in normalized_pi],
                "original_row_pi": [str(z) for z in mapped_dual],
                "excluded_convexity_multiplier": str(C.rational(supplied_dual[-1]))}
        except (ValueError, TypeError, OverflowError) as exc:
            mapped_dual = None
            result["returned_dual_mapping"] = {"available": False, "omission": str(exc)}
    saved = {"method": METHODS[method], "solver_status": raw["solver_status"],
             "x": raw.get("terminal_x"), "returned_dual": mapped_dual, "projection_residual": None}
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    postsolve = C.certify(original, canonical, saved)
    result["postsolve"] = postsolve
    verified = False
    verification_error = None
    try:
        verified = verify_original_input_certificate(original, postsolve)
    except (AssertionError, ValueError, TypeError) as exc:
        verification_error = type(exc).__name__ + ": " + str(exc)
    result["independent_original_input_verification"] = {
        "passed": verified, "error": verification_error,
        "checks": "exact original equalities, all finite bounds, primal objective, original-row dual box bound and gap",
        "uses_known_optimum": False}
    result["verified_feasible"] = verified
    certificate = postsolve.get("certificate")
    accepted = bool(verified and certificate and C.Q(certificate["gap"]) == 0
                    and certificate["quality"] == "exact_optimum")
    result["accepted_exact"] = accepted
    unchanged = postsolve.get("primal_source") == "unchanged"
    completed = raw["solver_status"] == "completed"
    result["accepted_original_solver_point"] = bool(accepted and unchanged and completed)
    if accepted:
        if completed:
            result["result_kind"] = "exact_original_point" if unchanged else "exact_reconstructed_point"
        else:
            result["result_kind"] = "exact_retained_point_after_solver_stop" if unchanged else "exact_reconstructed_point_after_solver_stop"
    elif verified:
        result["result_kind"] = "verified_feasible_point_with_nonzero_gap"
    else:
        result["result_kind"] = "uncertified_failure"
    result["acceptance_scope"] = (
        "accepted_exact concerns the independently verified rational point in postsolve.certificate.x; "
        "raw_solver.solver_status is unchanged. A reconstructed/retained-point certificate after a solver stop "
        "does not relabel that solver call as completed. Nonzero gaps are never exact successes.")
    result["postprocessing_wall_s_diagnostic_only"] = time.perf_counter()-start_wall
    result["postprocessing_cpu_s_diagnostic_only"] = time.process_time()-start_cpu
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ with finite binary64 A,b,c,l,u")
    parser.add_argument("--method", choices=tuple(METHODS), default="H", help="H: affine; D: pure dual; N: LP-Newton")
    parser.add_argument("--wall-limit", type=float, default=10.0, help="Solver-call wall limit in seconds (default: 10; not a complexity bound)")
    parser.add_argument("--output", type=Path, help="Write JSON to a NEW file; existing files are never overwritten")
    args = parser.parse_args()
    if not math.isfinite(args.wall_limit) or args.wall_limit <= 0:
        parser.error("--wall-limit must be finite and positive")
    if not args.input.is_file():
        parser.error("input file does not exist")
    if args.output:
        if args.output.exists():
            parser.error("refusing to overwrite an existing output file")
        if args.output.resolve() == args.input.resolve():
            parser.error("output must differ from the input file")
    try:
        result = solve(args.input, args.method, args.wall_limit)
    except Exception as exc:
        result = {"input_name": args.input.name, "original_input_sha256": C.sha(args.input),
                  "method": METHODS[args.method], "accepted_exact": False,
                  "accepted_original_solver_point": False, "certified_equality_infeasible": False,
                  "verified_feasible": False, "result_kind": "uncertified_input_or_runtime_failure",
                  "error": type(exc).__name__ + ": " + str(exc), "known_reference_or_supplied_transform_used": False}
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            stream.write(payload)
        print(json.dumps({"output": str(args.output), "accepted_exact": result["accepted_exact"],
                          "result_kind": result["result_kind"]}, sort_keys=True))
    else:
        sys.stdout.write(payload)
    return 0 if result["accepted_exact"] or result["certified_equality_infeasible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
