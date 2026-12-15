# Index: where each table and figure comes from

This release (v2.1.3) is the single data set for the article *An LP-Feasible Method with Finite Termination for Linear Programming with Box Constraints* (Y. Matsuno and J. Shi) and its Online Resource 1. It holds the code, instance generators with seeds, instances, per-run records and solution vectors of every numerical experiment (Section 4 and Online Resource 1). The archive `lpf-box-data-v2.1.3.zip` attached to the release contains this whole tree, plus the 250-LP instance files (`r2_block_lpf/exp/instances/`, `r2_block_lpf/exp_supp/instances/`), placed where the scripts read them.

## Start here: the integrated run tables (`data/`)

| File | Rows | Content |
|---|---:|---|
| `runs_60lp.csv` | 300 | Section 4.1: 60 LPs × 5 methods (Table 1) |
| `runs_250lp.csv` | 2500 | Section 4.2: 250 LPs × 10 methods and block sizes (Table 2, Fig. 2; Tables S8–S10) |
| `runs_structured.csv` | 585 | Section 4.3: 135 structured LPs, BLF and five HiGHS settings, plus the exact ratio rule for m = 1 (Fig. 3; Table S11) |
| `instances.csv` | 400 | every instance: experiment, family, n, m, seed, file, SHA-256 and generator script |

All run tables share one schema:

| Column | Meaning |
|---|---|
| `study` | experiment of Section 4: `60lp` (Section 4.1), `250lp` (Section 4.2) or `structured` (Section 4.3) |
| `instance_id`, `family`, `family_label`, `n`, `m`, `seed` | instance; `family_label` is the name used in the paper (the family stored as `r1draft` is called *Positive*) |
| `method`, `method_label`, `K` | solver as stored in the original records and as named in the paper; `K` = number of blocks |
| `status` | status in the original record (`completed`, `time_limit`, `numerical_failure`, `accuracy_failure`, `skipped_after_timeouts`, `skipped_larger_size`, …) |
| `success` | 1 if the run counts as solved in the paper: completed, relative objective error, scaled equality residual and bound violation all ≤ 1e-7 |
| `objective`, `reference_objective`, `rel_error` | returned objective, reference (HiGHS) objective, relative error \|f − f*\| / (1 + \|f*\|) |
| `eq_residual`, `bound_violation` | accuracy of the returned point |
| `wall_s`, `cpu_s`, `time_limit_s` | timings in seconds and the wall-time limit |
| `outer_iterations`, `safeguard_calls`, `pool_size` | algorithm counters, where recorded |
| `source_record` | the original record the row was copied from (file, run id or line) |

Numbers are copied from the original records without change. `python data/build_data.py` rebuilds the four CSV files from those records, and `python data/verify_data.py` recomputes Table 1, every cell of Table 2, the counts and ratios quoted in Sections 4.1–4.3, the Fig. 2 profile points and all 27 Fig. 3 bars, and compares them with the published values (48 checks; all match).

## Main paper

| Item | Data | Code that produced it |
|---|---|---|
| Fig. 1 (geometry of the examples) | none (exact examples, Section 2) | — |
| Table 1, Section 4.1 (60 LPs, dual reuse) | `data/runs_60lp.csv`; full records, vectors and traces in `studies/matched/` (archive `LPFeasible_dual_reuse_comparison.zip`) | `studies/code/matched/experiments/dual_reuse_v4/` (`fastpath.py`, `driver.py`); instances `experiments/instances/`, generator `experiments/benchmark.py` |
| Table 2, Fig. 2, Section 4.2 (250 LPs) | `data/runs_250lp.csv`; original records `r2_block_lpf/exp*/runs/`, solutions `r2_block_lpf/exp*/solutions/` | `r2_block_lpf/code_dec1/`, `r2_block_lpf/exp/driver.py`; generators `r2_block_lpf/exp/generate.py`, `r2_block_lpf/exp_supp/generate.py`; tables `r2_block_lpf/tables/make_tables.py` |
| Fig. 3, Section 4.3 (structured problems) | `data/runs_structured.csv`; `r2_block_lpf/tables_final/structured_summary.json` | `r2_block_lpf/structured/run_struct.py`; generator `r2_block_lpf/structured/run_struct_gen.py`; selection and summary `r2_block_lpf/tables_final/make_struct_table.py` |

## Online Resource 1

| Item | Data and code |
|---|---|
| Sections S2–S5, Fig. S1 | theory and exact examples; numerical checks of the theory in `research_v3/` |
| Sections S6.1–S6.4 (implementation, families, matched results, diagnostics) | `experiments/` (`results_full.json`, `summary.csv`, `supplementary_*`, `matched_v2/`) |
| Section S6.5, Fig. S2 (conditioning) | `experiments/conditioning_v2/` |
| Section S6.6, Tables S1–S2 (persistent masters) | `experiments/persistent_v3/` |
| Section S6.7, Tables S3–S4 (certification, equality reduction) | `experiments/certification_v3/` |
| Section S6.8, Table S5, Fig. S3 (dual reuse, 300 runs) | `data/runs_60lp.csv`, `studies/matched/` |
| Section S6.9, Table S6 (conditioning on two machines) | `studies/conditioning/` |
| Section S6.10, Section S8, Figs. S4–S5 (quota allocations, first affine candidate) | `studies/pilots/`, code in `studies/code/` (`structure/`, `highs/`, `selection/`, `row_diagnostic/`, `pilot_audit/`), `studies/check_profit_margins.py` |
| Section S6.11, Table S7 (dual reuse after equality reduction) | `studies/conditioning_certified/` |
| Section S9 (blocks) | `r2_block_lpf/BLOCK_THEORY.md`, `r2_block_lpf/code_dec1/` |
| Section S10, Tables S8–S10 | `data/runs_250lp.csv`, `data/instances.csv`; Table S9 (geometric step vs dual pricing) uses methods `dual2` and `dual_K*` |
| Section S11, Table S11 | `data/runs_structured.csv`, `r2_block_lpf/tables_final/` |

## Instances, generators and seeds

* 60 LPs: `experiments/instances/*.npz` (in the repository), listed with seeds in `experiments/instance_manifest.json`; generator `experiments/benchmark.py` (`generate(family, m, n, seed)`).
* 250 LPs: files in `r2_block_lpf/exp/instances/` and `r2_block_lpf/exp_supp/instances/` of the archive (checksums `SHA256_instances.txt` in the same two folders); seeds in `r2_block_lpf/exp*/instance_manifest.json`; generators `r2_block_lpf/exp/generate.py` and `r2_block_lpf/exp_supp/generate.py`.
* Structured LPs (n up to 10^6): regenerated from the seed by `r2_block_lpf/structured/run_struct_gen.py`; `instances.csv` gives the SHA-256 of the generated data.
* Instances of the experiments in `studies/` are inside their archives together with their records.

## Checksums

`data/SHA256SUMS` lists every file of `data/` and `studies/`; `FILE_MANIFEST.sha256` lists every file of the repository. Check with `shasum -a 256 -c data/SHA256SUMS` from the repository root.

## Software

Python 3.12, NumPy 2.3.5, SciPy 1.18.1 with its bundled HiGHS 1.12.0; Intel Core i9-9980HK. See `r2_block_lpf/requirements.txt`.
