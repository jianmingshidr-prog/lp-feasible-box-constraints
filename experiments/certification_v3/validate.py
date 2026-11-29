"""Independent artifact checking, followed by withheld-truth validation only."""
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

import certifier as IO  # Only file I/O/hashing: no generator or bound routines used.

HERE = Path(__file__).resolve().parent


def verify_original_input_certificate(arrays, record):
    A, b, c, l, u = arrays
    certificate = record.get("certificate")
    if certificate is None:
        return False
    x = [Fraction(v) for v in certificate["x"]]
    pi = [Fraction(v) for v in certificate["pi"]]
    assert len(x) == len(c) and len(pi) == len(b)
    for row, rhs in zip(A, b):
        assert sum((a*z for a,z in zip(row, x)), Fraction(0)) == rhs
    assert all(lo <= z <= hi for lo,z,hi in zip(l, x, u))
    lower = sum((a*z for a,z in zip(c, x)), Fraction(0))
    upper = sum((p*rhs for p,rhs in zip(pi, b)), Fraction(0))
    for j in range(len(c)):
        reduced = c[j] - sum((pi[i]*A[i][j] for i in range(len(b))), Fraction(0))
        upper += max(l[j]*reduced, u[j]*reduced)
    assert lower == Fraction(certificate["lower"])
    assert upper == Fraction(certificate["upper"])
    assert upper - lower == Fraction(certificate["gap"]) >= 0
    threshold = Fraction(1, 10_000_000)*(1+abs(lower))
    assert threshold == Fraction(certificate["acceptance_gap"])
    expected = "exact_optimum" if upper == lower else "bounded_gap" if upper-lower <= threshold else "feasible_gap_open"
    assert record["outcome"] == certificate["quality"] == expected
    return True


def main():
    # Frozen outputs must exist before any stored truth file is opened.
    output_path = HERE / "outcomes.json"
    outcomes = json.loads(output_path.read_text())
    output_hash = IO.sha(output_path)
    protocol = json.loads((HERE / "protocol.json").read_text())
    assert IO.sha(HERE / "protocol.json") == outcomes["protocol_sha256"]
    for name, digest in protocol["code_sha256"].items():
        assert IO.sha(HERE / name) == digest
    records = []
    independently_verified = 0
    for item in outcomes["records"]:
        path = HERE / "records" / (item["run_id"] + ".json")
        assert IO.sha(path) == item["sha256"]
        r = json.loads(path.read_text())
        inp = HERE / r["input_file"]
        assert IO.sha(inp) == r["input_sha256"]
        arrays = IO.read_npz(inp)
        independently_verified += verify_original_input_certificate(arrays, r)
        records.append(r)
    # Only now consult stored known optima and old audit outcomes, for validation.
    truth_consistent = 0
    truth_hashes = {}
    cross = Counter()
    for r in records:
        truth_path = HERE.parent / "conditioning_v2" / "inputs" / (r["case_id"] + "_certificate.json")
        truth_hashes[str(truth_path.relative_to(HERE.parent))] = IO.sha(truth_path)
        truth = json.loads(truth_path.read_text())
        optimum = Fraction(truth["optimal_value_rational"])
        cert = r.get("certificate")
        if cert:
            assert Fraction(cert["lower"]) <= optimum <= Fraction(cert["upper"])
            if r["outcome"] == "exact_optimum":
                assert Fraction(cert["lower"]) == optimum
            truth_consistent += 1
        original_path = HERE.parent / "conditioning_v2" / "records" / (r["run_id"] + ".json")
        original = json.loads(original_path.read_text())
        original_success = original["solver_status"] == "completed" and original["independent_check"]["independently_accurate"]
        original_category = "accurate_normal" if original_success else "inaccurate_normal" if original["solver_status"] == "completed" else "numerical_stop"
        cross[(r["method"], original_category, r["outcome"], r.get("primal_source", "none"))] += 1
    canonical_by_n = {}
    for case in protocol["cases"]:
        item = json.loads((HERE / "canonical" / (case["case_id"] + ".json")).read_text())["rref"]
        key = json.dumps([item["C"], item["d"]], sort_keys=True)
        canonical_by_n.setdefault(item["variables"], set()).add(key)
    result = {"pass": True, "frozen_outcomes_sha256_before_truth_access": output_hash,
              "attempts": len(records), "independently_verified_feasible_gap_artifacts": independently_verified,
              "artifacts_bracketing_withheld_optimum": truth_consistent,
              "withheld_truth_used_only_after_outcomes": True,
              "withheld_truth_sha256": truth_hashes,
              "distinct_exact_rref_systems_by_n": {str(n): len(v) for n,v in canonical_by_n.items()},
              "cross_tabulation": [{"method": k[0], "original_category": k[1],
                                    "certifier_outcome": k[2], "primal_source": k[3], "count": n}
                                   for k,n in sorted(cross.items())]}
    IO.dump(HERE / "validation.json", result)
    print(json.dumps({k:v for k,v in result.items() if k != "withheld_truth_sha256"}, indent=2))


if __name__ == "__main__":
    main()
