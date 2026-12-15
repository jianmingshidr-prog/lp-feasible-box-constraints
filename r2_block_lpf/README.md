# Block LP-Feasible: code and data for the second revision (v2.1.1)

Code and data for the second revision of "An LP-Feasible Method with Finite Termination for
Linear Programming with Box Constraints". Earlier releases (v1.x) hold the code of the first revision.
The instances of the 250-LP study are in the release asset `r2_instances_v2.0.0.zip` of release v2.0.0 (unchanged; see `SHA256SUMS_instances.txt` there).
The structured instances are regenerated from their seeds.

## Requirements
Python 3.12 with the packages in `requirements.txt` (numpy 2.3.5, scipy 1.18.1,
matplotlib 3.11.2; HiGHS 1.12 is the copy bundled with SciPy). MATLAB (R2025b used) only for `matlab_fixed/` and `matlab_diag/`.

## Layout
| Folder | Content | Paper |
|---|---|---|
| `blocklpf_v2/` | final method (Block LP-Feasible, K = 2m, Algorithms 1-2) | Sections 3.1, 4.2-4.3 |
| `blocklpf/` | first block version; `blocklpf_v3/` adds the stall pricing rule and a self Phase I | Supplement S10.3, Sec. 4.3 |
| `exp/`, `exp_v2/` | main study (4 families, 200 instances): protocol, per-run JSONL records, solution vectors, result tables | Table 2, Fig. 2, Supplement Table S10 |
| `exp_supp/`, `exp_supp_v2/` | R1-draft family (50 instances) | Supplement Table S8 |
| `code_dec1/` | LP-Newton and HiGHS benchmark drivers used by the studies | Sec. 4.2 |
| `structured/` | registered structured study: few-rows and continuous resource-allocation families up to n = 1e6, HiGHS settings, paired pricing test (`studyA_test.jsonl`) | Sec. 4.3, Fig. 3, Supplement Tables S9, S11 |
| `matlab_fixed/` | corrected copy of the first-revision MATLAB scripts and the 16-instance cross-check | Sec. 4.4, Supplement S12 |
| `matlab_diag/` | logging copy that compares the R1 geometric vertex with dual pricing | Sec. 4.4, Supplement S12 |
| `tables/make_tables.py` | regenerates the tables of the 250-LP study from the run records | |
| `tables_final/` | `make_struct_table.py` (exact script that produces Supplement Table S11 and `structured_summary.json`, the data of Fig. 3 of the paper) and the generated tables | |
| `BLOCK_THEORY.md` | notes on the theory and design decisions | |

## Reproduction
1. Unzip the instances asset into this folder (it creates `exp/instances`, `exp_supp/instances`).
2. Main study: see `exp/protocol.json` and `exp_v2/protocol.json` (amendment run with the final version); the drivers
   are `exp*/driver.py` and `exp*/job.py`. Per-run records are in `exp*/runs/` and summarized in `exp*/results/`.
3. Tables: `python tables/make_tables.py`.
4. Structured study: `structured/protocol_v3.json` registers families, seeds and methods;
   `python structured/run_struct.py <family> <m> <n> <seed>` runs one instance
   (instances are regenerated from the seed by `structured/run_struct_gen.py`);
   `make_struct_table.py` and `make_pricing_table.py` build the tables.

## Notes
- Numbering follows the final submitted revision: Fig. 3 (structured problems), Supplement Tables S8 (R1-draft family), S9 (pricing test), S10 (per-instance results) and S11 (structured problems). Release v2.1.1 changes only this README and the root metadata; all code and data are identical to v2.1.0.
- Timing was single-threaded, one run at a time where stated in the protocols. `structured/machine_load_log.txt`
  records the 1-minute load average during the structured study.
- Structured study, final records: BLF runs with the fixed Phase I are in `structured/studyB_blf_v3fix.jsonl`, HiGHS runs in
  `studyB.jsonl` and `studyB_m2.jsonl`, the ratio rule in `studyB_greedy.jsonl`. `structured/progress.log` records when each run
  started; runs that overlapped a load spike are listed in `structured/flagged_records.json` and were repeated
  (`m2_rerun.jsonl`; the replaced records are kept in `studyB_m2.jsonl.orig`). The HiGHS time split (`studyB_highs_detail.jsonl`)
  was partly run before the progress log existed and is used only qualitatively.
- The v2.0.0 structured BLF timings predate the Phase I fix and are superseded.
- The timing table of the first revision is withdrawn (see `matlab_fixed/`).

## License and citation
See `LICENSE` and `CITATION.cff` at the repository root.
