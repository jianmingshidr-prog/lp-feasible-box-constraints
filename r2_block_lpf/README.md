# Block LP-Feasible: code and data for the second revision (v2.0.0)

Code and data for the second revision of "An LP-Feasible Method with Finite Termination for
Linear Programming with Box Constraints". Earlier releases (v1.x) hold the code of the first revision.
The instances are in the release asset `r2_instances_v2.0.0.zip` (see `SHA256SUMS_instances.txt` there).

## Requirements
Python 3.12 with the packages in `requirements.txt` (numpy 2.3.5, scipy 1.18.1,
matplotlib 3.11.2; HiGHS 1.12 is the copy bundled with SciPy). MATLAB (R2025b used) only for `matlab_fixed/` and `matlab_diag/`.

## Layout
| Folder | Content | Paper |
|---|---|---|
| `blocklpf_v2/` | final method (Block LP-Feasible, K = 2m, Algorithms 1-2) | Sections 3-6 |
| `blocklpf/` | first block version; `blocklpf_v3/` adds the stall pricing rule and a self Phase I | Sec. 6, Table "pricing" |
| `exp/`, `exp_v2/` | main study (4 families, 200 instances): protocol, per-run JSONL records, solution vectors, result tables | Tables "summary", "instances", Fig. profile |
| `exp_supp/`, `exp_supp_v2/` | R1-draft family (50 instances) | supplement |
| `code_dec1/` | LP-Newton and HiGHS benchmark drivers used by the studies | Sec. 6 |
| `structured/` | registered structured study: few-rows and continuous resource-allocation families up to n = 1e6, HiGHS settings, paired pricing test (`studyA_test.jsonl`) | Sec. 6.3-6.4, Tables "pricing", "structured" |
| `matlab_fixed/` | corrected copy of the first-revision MATLAB scripts and the 16-instance cross-check | Sec. 6.5 |
| `matlab_diag/` | logging copy that compares the R1 geometric vertex with dual pricing | Sec. 6.5 |
| `tables/make_tables.py` | regenerates the paper tables from the run records | |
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
- Timing was single-threaded, one run at a time where stated in the protocols. `structured/machine_load_log.txt`
  records the 1-minute load average during the structured study.
- The BLF timings of the structured study in this release were run before a Phase I scaling fix
  (`blocklpf_v3`, which is included); they are provisional and will be replaced in release v2.1.0.
- The timing table of the first revision is withdrawn (see `matlab_fixed/`).

## License and citation
See `LICENSE` and `CITATION.cff` at the repository root.
