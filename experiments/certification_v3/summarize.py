"""Read-only aggregation of immutable audit records; performs no LP solves."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import statistics

import certifier as IO

HERE = Path(__file__).resolve().parent
METHODS = ("guarded_hybrid", "pure_dual", "lp_newton")


def stats(values):
    return {"observations": len(values), "total": sum(values),
            "median": statistics.median(values) if values else None,
            "minimum": min(values) if values else None,
            "maximum": max(values) if values else None}


def maximum_change(rows):
    values = [Fraction(r["max_absolute_primal_change"]) for r in rows
              if r.get("primal_source") not in (None, "unchanged")]
    largest = max(values, default=Fraction(0))
    return {"rational": str(largest), "float": float(largest), "repaired_artifacts": len(values)}


def main(normalized=False):
    base = HERE / "normalized_solve_v1" if normalized else HERE
    outputs = json.loads((base / "outcomes.json").read_text())
    validation = json.loads((base / "validation.json").read_text())
    assert validation["pass"]
    digest = IO.sha(base / "outcomes.json")
    assert validation["frozen_outcomes_sha256_before_truth_access"] == digest
    records = []
    for item in outputs["records"]:
        path = base / "records" / (item["run_id"] + ".json")
        assert IO.sha(path) == item["sha256"]
        records.append(json.loads(path.read_text()))
    methods = {}
    for method in METHODS:
        outer = [r for r in records if r["method"] == method]
        rows = [r["postsolve"] for r in outer] if normalized else outer
        exact = [r for r in rows if r["outcome"] == "exact_optimum"]
        outcomes = Counter(r["outcome"] for r in rows)
        costs = [r["certification_wall_s_diagnostic_only"] for r in outer] if normalized else [r["elapsed_seconds_diagnostic_only"] for r in rows]
        info = {"attempts": len(rows),
                "unchanged_exact": sum(r.get("primal_source") == "unchanged" for r in exact),
                "repaired_exact": sum(r.get("primal_source") != "unchanged" for r in exact),
                "exact_total": len(exact), "bounded_gap": outcomes["bounded_gap"],
                "open_gap": outcomes["feasible_gap_open"], "repair_failed": outcomes["repair_failed"],
                "missing_candidate": outcomes["missing_candidate"],
                "other_rejections": sum(v for k,v in outcomes.items() if k not in
                    {"exact_optimum", "bounded_gap", "feasible_gap_open", "repair_failed", "missing_candidate"}),
                "certified_feasible_artifacts": sum(r.get("certificate") is not None for r in rows),
                "primal_sources_for_exact": dict(Counter(r["primal_source"] for r in exact)),
                "dual_sources_for_exact": dict(Counter(r["certificate"]["dual_source"] for r in exact)),
                "original_solver_status": dict(Counter(r["original_solver_status"] for r in rows)),
                "exact_certificates_from_original_noncompletion": sum(r["original_solver_status"] != "completed" for r in exact),
                "maximum_repair_change_all_feasible": maximum_change(rows),
                "maximum_repair_change_exact_certificates": maximum_change(exact),
                "postprocessing_wall_s_diagnostic_only": stats(costs)}
        assert sum(info[k] for k in ("unchanged_exact", "repaired_exact", "bounded_gap", "open_gap",
                                    "repair_failed", "missing_candidate", "other_rejections")) == len(rows)
        if normalized:
            info["solver_wall_s_diagnostic_only"] = stats([r["raw_solver"]["solver_wall_s_diagnostic_only"]
                for r in outer if "solver_wall_s_diagnostic_only" in r["raw_solver"]])
            info["postprocessing_cpu_s_diagnostic_only"] = stats([r["certification_cpu_s_diagnostic_only"] for r in outer])
        methods[method] = info
    preproc = [json.loads(p.read_text()) for p in (base / ("preprocessing" if normalized else "canonical")).glob("*.json")]
    prep_key = "preprocessing_wall_s_diagnostic_only" if normalized else "elapsed_seconds_diagnostic_only"
    result = {"study": "generic_rref_fresh_solve_pipeline" if normalized else "reference_free_saved_candidate_certification",
              "summary_generator_sha256": IO.sha(Path(__file__)), "outcomes_sha256": digest,
              "validation_sha256": IO.sha(base / "validation.json"),
              "method_totals": methods, "attempts": len(records), "inputs": len(preproc),
              "preprocessing_wall_s_diagnostic_only": stats([r[prep_key] for r in preproc]),
              "preprocessing_cost_scope": "one measurement per input, shared by its three methods; not included in per-attempt postprocessing time",
              "timing_scope": "uncontrolled diagnostic costs, not a comparative performance experiment",
              "validation_pass": True,
              "known_optimum_used_in_certification": False,
              "repairs_are_new_points_not_original_solver_successes": True,
              "limitations": ["Existing 45 representations of three LPs, not a held-out benchmark",
                              "Exact rational row reduction can be expensive or produce large coefficients",
                              "Fixed repairs can fail or change a candidate materially",
                              "Open-gap points are feasible certificates, not optimality successes",
                              "No guarantee that a generic candidate admits this fixed certificate recovery"]}
    if normalized:
        result["exact_binary64_normalizations"] = sum(r["roundtrip_exact"] for r in preproc)
        result["preprocessing_cpu_s_diagnostic_only"] = stats([r["preprocessing_cpu_s_diagnostic_only"] for r in preproc])
    else:
        result["original_to_postprocess_cross_tabulation"] = validation["cross_tabulation"]
        result["distinct_exact_rref_systems_by_n"] = validation["distinct_exact_rref_systems_by_n"]
    IO.dump(base / "summary.json", result)
    print(json.dumps({m: {k: v for k,v in d.items() if k in
        ("attempts", "unchanged_exact", "repaired_exact", "exact_total", "bounded_gap", "open_gap", "repair_failed", "missing_candidate")}
        for m,d in methods.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--normalized", action="store_true")
    main(parser.parse_args().normalized)
