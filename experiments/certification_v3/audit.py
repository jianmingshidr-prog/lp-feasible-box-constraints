"""Frozen, reference-free certification audit of saved outputs (no solvers)."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time

import certifier as C

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "conditioning_v2"
METHODS = ("guarded_hybrid", "pure_dual", "lp_newton")
CODE = ("PROTOCOL_PRESET.txt", "certifier.py", "audit.py", "validate.py", "test_certifier.py")


def now():
    return datetime.now(timezone.utc).isoformat()


def extract_allowed(path, method):
    """Whitelist only; all reference/optimum/canonical-transform fields excluded."""
    raw = json.loads(path.read_text())
    point = raw.get("terminal_point")
    master = raw.get("last_master_dual")
    projections = raw.get("projection_trace") or []
    return {"method": method, "solver_status": raw["solver_status"],
            "x": point.get("x") if point else None,
            "returned_dual": master.get("pi") if master and method != "lp_newton" else None,
            "projection_residual": projections[-1].get("projection_residual")
                if projections and method == "lp_newton" else None,
            "original_record_sha256": C.sha(path)}


def verify_frozen(protocol):
    for name, digest in protocol["code_sha256"].items():
        if C.sha(HERE / name) != digest:
            raise RuntimeError("Frozen code/design changed: " + name)
    for case in protocol["cases"]:
        if C.sha(HERE / case["input"]) != case["input_sha256"]:
            raise RuntimeError("Original input changed: " + case["case_id"])
    for job in protocol["schedule"]:
        if C.sha(HERE / job["sanitized"]) != job["sanitized_sha256"]:
            raise RuntimeError("Sanitized candidate changed: " + job["run_id"])
        if C.sha(HERE / job["original_record"]) != job["original_record_sha256"]:
            raise RuntimeError("Original record changed: " + job["run_id"])


def prepare():
    path = HERE / "protocol.json"
    if path.exists():
        p = json.loads(path.read_text())
        verify_frozen(p)
        return p
    if list((HERE / "records").glob("*.json")):
        raise RuntimeError("Cannot prespecify after result records exist")
    inputs = sorted((SOURCE / "inputs").glob("*.npz"))
    if len(inputs) != 45:
        raise RuntimeError("Expected exactly 45 stored inputs")
    cases, schedule = [], []
    for path in inputs:
        case = path.stem
        cases.append({"case_id": case, "input": "../conditioning_v2/inputs/" + path.name,
                      "input_sha256": C.sha(path)})
        for method in METHODS:
            run = case + "__" + method
            original = SOURCE / "records" / (run + ".json")
            saved = extract_allowed(original, method)
            target = HERE / "sanitized" / (run + ".json")
            C.dump(target, saved)
            schedule.append({"run_id": run, "case_id": case, "method": method,
                             "sanitized": "sanitized/" + target.name,
                             "sanitized_sha256": C.sha(target),
                             "original_record": "../conditioning_v2/records/" + original.name,
                             "original_record_sha256": C.sha(original)})
    protocol = {"study": "reference_free_postsolve_certification_v3",
                "frozen_before_outcomes_utc": now(), "planned_attempts": 135,
                "known_optimum_or_transform_used_for_certification": False,
                "new_optimization_solver_calls": 0,
                "timing_claim": "none; elapsed seconds are uncontrolled diagnostics only",
                "code_sha256": {name: C.sha(HERE / name) for name in CODE},
                "cases": cases, "schedule": schedule,
                "python": sys.version, "platform": platform.platform(),
                "design": "PROTOCOL_PRESET.txt"}
    C.dump(HERE / "protocol.json", protocol)
    print("Frozen protocol before outcomes:", len(cases), "inputs,", len(schedule), "attempts")
    return protocol


def event(record):
    with (HERE / "attempts.jsonl").open("a") as f:
        f.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def run():
    protocol = prepare()
    digest = C.sha(HERE / "protocol.json")
    by_case = {}
    for case in protocol["cases"]:
        data = C.read_npz(HERE / case["input"])
        started = time.perf_counter()
        canonical = C.rref_system(data[0], data[1], n=len(data[2]))
        elapsed = time.perf_counter() - started
        # Verify row-combination witnesses before certifying any candidate.
        for row, rhs, weights in zip(canonical["C"], canonical["d"], canonical["T"]):
            assert [sum((weights[i] * data[0][i][j] for i in range(len(data[1]))), C.Q(0))
                    for j in range(len(data[2]))] == row
            assert C.dot(weights, data[1]) == rhs
        by_case[case["case_id"]] = (case, data, canonical)
        path = HERE / "canonical" / (case["case_id"] + ".json")
        if not path.exists():
            C.dump(path, {"case_id": case["case_id"], "input_sha256": case["input_sha256"],
                          "protocol_sha256": digest, "rref": C.canonical_record(canonical),
                          "elapsed_seconds_diagnostic_only": elapsed})
    for job in protocol["schedule"]:
        path = HERE / "records" / (job["run_id"] + ".json")
        if path.exists():
            old = json.loads(path.read_text())
            assert old["protocol_sha256"] == digest
            assert old["sanitized_sha256"] == job["sanitized_sha256"]
            continue
        event({"event": "start", "run_id": job["run_id"], "utc": now()})
        case, data, canonical = by_case[job["case_id"]]
        saved = json.loads((HERE / job["sanitized"]).read_text())
        started = time.perf_counter()
        result = C.certify(data, canonical, saved)
        result.update(run_id=job["run_id"], case_id=job["case_id"],
                      input_file=case["input"], input_sha256=case["input_sha256"],
                      original_record_sha256=job["original_record_sha256"],
                      sanitized_sha256=job["sanitized_sha256"], protocol_sha256=digest,
                      elapsed_seconds_diagnostic_only=time.perf_counter() - started)
        C.dump(path, result)
        event({"event": "finish", "run_id": job["run_id"], "utc": now(),
               "outcome": result["outcome"], "record_sha256": C.sha(path)})
    verify_frozen(protocol)
    rows = [json.loads((HERE / "records" / (j["run_id"] + ".json")).read_text())
            for j in protocol["schedule"]]
    outcomes = {"protocol_sha256": digest, "records": [
        {"run_id": j["run_id"], "sha256": C.sha(HERE / "records" / (j["run_id"] + ".json"))}
        for j in protocol["schedule"]], "by_method": {method: dict(Counter(
            r["outcome"] for r in rows if r["method"] == method)) for method in METHODS}}
    dest = HERE / "outcomes.json"
    if dest.exists():
        assert json.loads(dest.read_text()) == outcomes
    else:
        C.dump(dest, outcomes)
    flat = []
    for r in rows:
        cert = r.get("certificate") or {}
        flat.append({"case_id": r["case_id"], "method": r["method"],
                     "original_solver_status": r["original_solver_status"], "certifier_outcome": r["outcome"],
                     "primal_source": r.get("primal_source"), "changed_coordinates": r.get("changed_coordinates"),
                     "max_absolute_primal_change": r.get("max_absolute_primal_change"),
                     "lower_rational": cert.get("lower"), "upper_rational": cert.get("upper"),
                     "gap_rational": cert.get("gap"), "dual_source": cert.get("dual_source")})
    with (HERE / "per_instance.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)
    print(json.dumps(outcomes["by_method"], indent=2))
    print("Frozen outcomes SHA256", C.sha(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    args = parser.parse_args()
    prepare() if args.action == "prepare" else run()
