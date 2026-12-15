# Block LP-Feasible: numerical data and code (v2.1.3)

Numerical data and code for "An LP-Feasible Method with Finite Termination for
Linear Programming with Box Constraints". Earlier releases (v1.x) hold the code of an earlier prototype and its experiments.
The instances of the 250-LP experiment (Section 4.2) are in the release asset `r2_instances_v2.0.0.zip` of release v2.0.0 (unchanged; see `SHA256SUMS_instances.txt` there).
The structured instances are regenerated from their seeds.

## Requirements
Python 3.12 with the packages in `requirements.txt` (numpy 2.3.5, scipy 1.18.1,
matplotlib 3.11.2; HiGHS 1.12 is the copy bundled with SciPy). MATLAB (R2025b used) only for `matlab_fixed/` and `matlab_diag/`.

## Layout
| Folder | Content | Paper |
|---|---|---|
| `blocklpf_v2/` | final method (Block LP-Feasible, K = 2m, Algorithms 1-2) | Sections 3.1, 4.2-4.3 |
| `blocklpf/` | a simpler block variant (BLF$_1$, K = m/2); `blocklpf_v3/` adds the stall pricing rule and a self Phase I | Online Resource 1, Sec. S10.3; paper Sec. 4.3 |
| `exp/`, `exp_v2/` | main experiment of Section 4.2 (4 families, 200 instances): protocol, per-run JSONL records, solution vectors, result tables | Table 2, Fig. 2; Online Resource 1, Table S10 |
| `exp_supp/`, `exp_supp_v2/` | Positive family (50 instances; stored as `r1draft`) | Online Resource 1, Table S8 |
| `code_dec1/` | LP-Newton and HiGHS benchmark drivers used in Section 4.2 | Sec. 4.2 |
| `structured/` | registered structured experiment (Section 4.3): few-rows and continuous resource-allocation families up to n = 1e6, HiGHS settings, paired pricing test (`studyA_test.jsonl`) | Sec. 4.3, Fig. 3; Online Resource 1, Tables S9, S11 |
| `matlab_fixed/` | corrected copy of the earlier MATLAB prototype (v1.x) and its 16-instance cross-check | not used in the paper |
| `matlab_diag/` | logging copy that compares the prototype's geometric vertex with dual pricing | not used in the paper |
| `tables/make_tables.py` | regenerates the tables of Section 4.2 from the run records | |
| `tables_final/` | `make_struct_table.py` (exact script that produces Table S11 of Online Resource 1 and `structured_summary.json`, the data of Fig. 3 of the paper) and the generated tables | |
| `BLOCK_THEORY.md` | notes on the theory and design decisions | |

## Reproduction
1. Unzip the instances asset into this folder (it creates `exp/instances`, `exp_supp/instances`).
2. Section 4.2: see `exp/protocol.json` and `exp_v2/protocol.json` (amendment run with the final version); the drivers
   are `exp*/driver.py` and `exp*/job.py`. Per-run records are in `exp*/runs/` and summarized in `exp*/results/`.
3. Tables: `python tables/make_tables.py`.
4. Section 4.3: `structured/protocol_v3.json` registers families, seeds and methods;
   `python structured/run_struct.py <family> <m> <n> <seed>` runs one instance
   (instances are regenerated from the seed by `structured/run_struct_gen.py`);
   `make_struct_table.py` and `make_pricing_table.py` build the tables.

## Notes
- Numbering follows the paper and its Online Resource 1: Fig. 3 (structured problems), Tables S8 (Positive family, stored as `r1draft`), S9 (pricing test), S10 (per-instance results) and S11 (structured problems). Release v2.1.2 added the integrated data set of all studies (`../data/`, start with `../data/INDEX.md`); all computations and data in this folder are identical to v2.1.0.
- Timing was single-threaded, one run at a time where stated in the protocols. `structured/machine_load_log.txt`
  records the 1-minute load average during the structured experiment.
- Section 4.3, final records: BLF runs with the fixed Phase I are in `structured/studyB_blf_v3fix.jsonl`, HiGHS runs in
  `studyB.jsonl` and `studyB_m2.jsonl`, the ratio rule in `studyB_greedy.jsonl`. `structured/progress.log` records when each run
  started; runs that overlapped a load spike are listed in `structured/flagged_records.json` and were repeated
  (`m2_rerun.jsonl`; the replaced records are kept in `studyB_m2.jsonl.orig`). The HiGHS time split (`studyB_highs_detail.jsonl`)
  was partly run before the progress log existed and is used only qualitatively.
- The v2.0.0 structured BLF timings predate the Phase I fix and are superseded.
- The timings of the earlier MATLAB prototype should not be used (see `matlab_fixed/`).

## License and citation
See `LICENSE` and `CITATION.cff` at the repository root.
