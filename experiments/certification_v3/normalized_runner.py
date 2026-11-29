"""Prepared second-stage pipeline; `prepare` performs no fresh solver calls."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
import certifier as C

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OUT = HERE / "normalized_solve_v1"
METHODS = ("guarded_hybrid", "pure_dual", "lp_newton")
LIMIT = 10.0
FROZEN = {"certifier.py": HERE / "certifier.py", "normalized_runner.py": Path(__file__),
          "validate.py": HERE / "validate.py",
          "NORMALIZED_SOLVE_PRESET.txt": HERE / "NORMALIZED_SOLVE_PRESET.txt",
          "benchmark.py": EXP / "benchmark.py", "supplementary_hybrid.py": EXP / "supplementary_hybrid.py",
          "matched_driver.py": EXP / "matched_v2" / "matched_driver.py"}


def now():
    return datetime.now(timezone.utc).isoformat()


def freeze_check(p):
    for name, digest in p["source_sha256"].items():
        assert C.sha(FROZEN[name]) == digest, name
    for case in p["cases"]:
        assert C.sha(HERE / case["input"]) == case["input_sha256"], case["case_id"]


def prepare():
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists():
        p = json.loads(protocol_path.read_text()); freeze_check(p); return p
    if list((OUT / "records").glob("*.json")):
        raise RuntimeError("No retroactive protocol preparation")
    cases, schedule = [], []
    paths = sorted((EXP / "conditioning_v2" / "inputs").glob("*.npz"))
    assert len(paths) == 45
    for i, input_path in enumerate(paths):
        case = {"case_id": input_path.stem, "input": "../conditioning_v2/inputs/" + input_path.name,
                "input_sha256": C.sha(input_path)}
        cases.append(case)
        order = METHODS[i % 3:] + METHODS[:i % 3]
        for position, method in enumerate(order):
            schedule.append({"run_id": input_path.stem + "__" + method, "case_id": input_path.stem,
                             "method": method, "order_position": position + 1,
                             "method_order": list(order), "solver_wall_limit_s": LIMIT})
    p = {"study": "generic_exact_rref_fresh_solves_v1", "frozen_before_fresh_solves_utc": now(),
         "prior_candidate_audit_outcomes_sha256": C.sha(HERE / "outcomes.json"),
         "source_sha256": {name: C.sha(path) for name, path in FROZEN.items()},
         "planned_attempts": 135, "cases": cases, "schedule": schedule,
         "preprocessing_uses": "actual A,b only; rational RREF then binary64 conversion",
         "known_optimum_or_stored_transform_used": False,
         "solver_reference_argument": "None: recorder stores it but does not inspect it",
         "postsolve_certifier_uses": "original LP arrays and fresh terminal vector only",
         "timing_scope": "diagnostic preprocessing, solver and postprocessor times separately; no speed claim",
         "design": "NORMALIZED_SOLVE_PRESET.txt"}
    C.dump(protocol_path, p)
    print("Prepared second-stage protocol; no fresh solves:", len(schedule), "attempts")
    return p


def import_driver():
    spec = importlib.util.spec_from_file_location("certification_matched_driver", EXP / "matched_v2" / "matched_driver.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def fresh_candidate(driver, arrays, method):
    """Frozen solver functions; only observation hooks and existing D ablation."""
    B, G, np = driver.B, driver.G, driver.np
    original = (B.wolfe_project, B.lp, B.check_deadline, B.DEADLINE, G.geometric_direction)
    old_project, old_lp, old_deadline_check, old_deadline, old_geometry = original
    latest_projection, last_lp = {}, {}
    projection_trace = []
    lp_calls = 0
    rec = None
    x = None
    counts, history = {}, []
    status, error = "completed", ""

    def observed_projection(*args, **kwargs):
        px, vertices, weights, stats = old_project(*args, **kwargs)
        latest_projection.update(x=px, vertices=vertices, weights=weights,
                                 residual=args[0] @ px - args[1])
        projection_trace.append({"x": px, "vertices": vertices.T, "weights": weights,
                                 "residual": latest_projection["residual"], "stats": stats})
        return px, vertices, weights, stats

    def observed_lp(*args, **kwargs):
        nonlocal lp_calls
        lp_calls += 1
        result = old_lp(*args, **kwargs)
        last_lp["result"] = result
        return result

    def deadline_check():
        if B.DEADLINE is not None and time.perf_counter() >= B.DEADLINE:
            raise TimeoutError("10-second diagnostic solver wall limit")

    B.wolfe_project = observed_projection
    B.lp = observed_lp
    B.check_deadline = deadline_check
    G.geometric_direction = driver.geometry_disabled if method == "pure_dual" else old_geometry
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    B.DEADLINE = start_wall + LIMIT
    try:
        if method == "lp_newton":
            x, counts, history = B.lp_newton(*arrays)
        else:
            rec = driver.MatchedRecorder(arrays, None, method)
            x = G.guarded_hybrid(arrays, rec)
    except Exception as exc:
        error = str(exc)
        status = "time_limit" if isinstance(exc, TimeoutError) or "time limit" in error.lower() or time.perf_counter() >= B.DEADLINE else "numerical_failure"
        x = latest_projection.get("x") if method == "lp_newton" else rec.latest_x if rec else None
    finally:
        solver_wall, solver_cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
        B.wolfe_project, B.lp, B.check_deadline, B.DEADLINE, G.geometric_direction = original
    result = {"solver_status": status, "error": error, "method": method,
              "solver_wall_s_diagnostic_only": solver_wall, "solver_cpu_s_diagnostic_only": solver_cpu,
              "terminal_x": x, "lp_calls_attempted": lp_calls,
              "completed_projection_trace": projection_trace, "newton_counts": counts,
              "newton_history": history, "hybrid_state": rec.state if rec else None,
              "reference_objective_used": False}
    if rec is not None and rec.last_V is not None:
        indices = np.flatnonzero(rec.last_weights > 0)
        result["final_master_support"] = {"pool_indices": indices, "vertices": rec.last_V[:,indices].T,
                                           "weights": rec.last_weights[indices], "pool_size": rec.last_V.shape[1]}
    if method != "lp_newton" and "result" in last_lp and lp_calls > 1:
        result["last_normalized_master_dual"] = -np.asarray(last_lp["result"].eqlin.marginals)
    return driver.json_safe(result)


def event(record):
    with (OUT / "attempts.jsonl").open("a") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def run():
    p = prepare(); digest = C.sha(OUT / "protocol.json")
    driver = import_driver()
    # Read-only advisory lock acquisition: do not alter any old study file.
    lock = EXP / "matched_v2" / "serial_execution.lock"
    with lock.open("r") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        cases = {}
        for case in p["cases"]:
            original = C.read_npz(HERE / case["input"])
            start_wall, start_cpu = time.perf_counter(), time.process_time()
            canonical = C.rref_system(original[0], original[1], n=len(original[2]))
            normalized_rational = (canonical["C"], canonical["d"], original[2], original[3], original[4])
            arrays, conversion_error = None, None
            try:
                arrays = tuple(driver.np.array([[float(z) for z in row] for row in a] if i == 0
                                else [float(z) for z in a], dtype=float) for i,a in enumerate(normalized_rational))
                arrays = (arrays[0].reshape((canonical["rank"], len(original[2]))),) + arrays[1:]
                finite = all(driver.np.all(driver.np.isfinite(a)) for a in arrays)
                if not finite:
                    conversion_error = "nonfinite binary64 conversion"
            except (OverflowError, ValueError) as exc:
                finite = False
                conversion_error = str(exc)
            roundtrip = finite and all(C.Q(float(v)) == q for array, exact in zip(arrays, normalized_rational)
                for v,q in zip(array.flat, [z for row in exact for z in row] if array.ndim == 2 else exact))
            prep_wall, prep_cpu = time.perf_counter()-start_wall, time.process_time()-start_cpu
            meta = {"case_id": case["case_id"], "input_sha256": case["input_sha256"],
                    "rref": C.canonical_record(canonical), "normalized_binary64_arrays": [a.tolist() for a in arrays] if finite else None,
                    "roundtrip_exact": bool(roundtrip), "finite_conversion": bool(finite),
                    "conversion_error": conversion_error,
                    "preprocessing_wall_s_diagnostic_only": prep_wall,
                    "preprocessing_cpu_s_diagnostic_only": prep_cpu,
                    "protocol_sha256": digest}
            prep_path = OUT / "preprocessing" / (case["case_id"] + ".json")
            if prep_path.exists():
                old = json.loads(prep_path.read_text()); assert old["input_sha256"] == case["input_sha256"]
                assert old["normalized_binary64_arrays"] == meta["normalized_binary64_arrays"]
                meta = old
            else:
                C.dump(prep_path, meta)
            cases[case["case_id"]] = case, original, canonical, arrays, meta
        for job in p["schedule"]:
            dest = OUT / "records" / (job["run_id"] + ".json")
            if dest.exists():
                assert json.loads(dest.read_text())["protocol_sha256"] == digest
                continue
            case, original, canonical, arrays, prep = cases[job["case_id"]]
            event({"event": "start", "run_id": job["run_id"], "utc": now()})
            if canonical["inconsistent"] or not prep["finite_conversion"]:
                raw = {"method": job["method"], "solver_status": "preprocessing_rejected", "terminal_x": None}
            else:
                raw = fresh_candidate(driver, arrays, job["method"])
            saved = {"method": job["method"], "solver_status": raw["solver_status"],
                     "x": raw.get("terminal_x"), "returned_dual": None, "projection_residual": None}
            start_wall, start_cpu = time.perf_counter(), time.process_time()
            certified = C.certify(original, canonical, saved)
            cert_wall, cert_cpu = time.perf_counter()-start_wall, time.process_time()-start_cpu
            record = {**job, "input_file": case["input"], "input_sha256": case["input_sha256"],
                      "protocol_sha256": digest, "preprocessing_file": "preprocessing/" + case["case_id"] + ".json",
                      "raw_solver": raw, "postsolve": certified,
                      "certification_wall_s_diagnostic_only": cert_wall,
                      "certification_cpu_s_diagnostic_only": cert_cpu}
            C.dump(dest, record)
            event({"event": "finish", "run_id": job["run_id"], "utc": now(),
                   "solver_status": raw["solver_status"], "certifier_outcome": certified["outcome"],
                   "record_sha256": C.sha(dest)})
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
    freeze_check(p)
    records = [json.loads((OUT / "records" / (j["run_id"] + ".json")).read_text()) for j in p["schedule"]]
    summary = {"protocol_sha256": digest, "records": [{"run_id": j["run_id"],
        "sha256": C.sha(OUT / "records" / (j["run_id"] + ".json"))} for j in p["schedule"]],
        "by_method": {m: {"solver_status": dict(Counter(r["raw_solver"]["solver_status"] for r in records if r["method"] == m)),
                          "certificate_outcome": dict(Counter(r["postsolve"]["outcome"] for r in records if r["method"] == m))} for m in METHODS}}
    target = OUT / "outcomes.json"
    if target.exists(): assert json.loads(target.read_text()) == summary
    else: C.dump(target, summary)
    print(json.dumps(summary["by_method"], indent=2))


def validate():
    # The independent original-input certificate verifier does not use RREF.
    from validate import verify_original_input_certificate
    p = prepare(); outcomes = json.loads((OUT / "outcomes.json").read_text())
    outcome_hash = C.sha(OUT / "outcomes.json")
    records = []
    for item in outcomes["records"]:
        path = OUT / "records" / (item["run_id"] + ".json")
        assert C.sha(path) == item["sha256"]
        r = json.loads(path.read_text()); data = C.read_npz(HERE / r["input_file"])
        assert C.sha(HERE / r["input_file"]) == r["input_sha256"]
        verify_original_input_certificate(data, r["postsolve"])
        records.append(r)
    truth_pass = 0
    for r in records:
        cert = r["postsolve"].get("certificate")
        if cert:
            truth = json.loads((EXP / "conditioning_v2" / "inputs" / (r["case_id"] + "_certificate.json")).read_text())
            optimum = C.Q(truth["optimal_value_rational"])
            assert C.Q(cert["lower"]) <= optimum <= C.Q(cert["upper"])
            truth_pass += 1
    result = {"pass": True, "attempts": len(records), "verified_artifacts": truth_pass,
              "frozen_outcomes_sha256_before_truth_access": outcome_hash,
              "no_known_optimum_used_for_preprocessing_solving_or_certification": True}
    C.dump(OUT / "validation.json", result); print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("action", choices=("prepare", "run", "validate"))
    action = parser.parse_args().action
    {"prepare": prepare, "run": run, "validate": validate}[action]()
