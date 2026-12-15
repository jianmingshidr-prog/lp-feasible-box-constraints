# Dual reuse after exact equality reduction

This study supplies Supplement §S6.11 and Table S11. Keep this directory inside the extracted code and data package. The relative paths lead to the solver, the exact certifier and the original 45 inputs.

## What changed

The earlier Intel Mac run of the persistent solver with full-support dual reuse passed the independent tolerance checks on 23 of 45 supplied systems. We held the inputs and solver fixed and reduced the augmented equality matrix by exact rational elimination before each fresh solve. All 45 reduced systems could be converted to binary64 exactly. Fifteen representations of each LP gave the same reduced problem, leaving three distinct LPs.

| Variables | Inputs | Previous passes | Passes after reduction | Certified unchanged | Certified after reconstruction |
|---:|---:|---:|---:|---:|---:|
| 4 | 15 | 8 | 15 | 15 | 0 |
| 16 | 15 | 8 | 15 | 15 | 0 |
| 40 | 15 | 7 | 15 | 0 | 15 |
| Total | 45 | 23 | 45 | 30 | 15 |

A pass requires normal completion and independent checks of the raw point against the canonical equations, box and reference objective at tolerance 1e-7. Certification separately checks feasibility and equality of the primal objective and dual upper bound in rational arithmetic on the original data. The 15 reconstructed points each changed in 12 coordinates. The largest absolute change was 3/9007199254740992. All 45 final gaps were zero. This small study tests sensitivity to the representation of the equations. The timings describe the cost of the three stages on one machine.

## Protocol and records

- [protocol.json](protocol.json) specifies a single shuffled pass with seed 290045, one thread, the original 60-second solve limit, execution order and input and code hashes. [environment.json](environment.json) identifies the machine and software versions.
- [run.py](run.py) uses only the five input arrays, reduces the equalities, calls the persistent solver with phase I and dual reuse, and attempts exact certification without a supplied multiplier. The optional first-vertex shortcut is disabled. Each record preserves the original solver return separately from the certificate.
- [frozen_outputs.json](frozen_outputs.json) lists the record hashes saved before independent validation. [verify.py](verify.py) checks the row reduction, certificates and stored output. The withheld benchmarks are used for the independent tolerance checks on the raw returns.
- [index.csv](index.csv) gives one row per input with diagnostics, exact objective and bound, support sizes, reuse counts, timings in seconds and the associated record. Match case_id to method reuse in [paired_outcomes.csv](../conditioning/paired_outcomes.csv) for the earlier x86_64 observations. [summary.json](summary.json) aggregates the results.
- Each [record](records/) contains reduction, run.terminal_point.x, run.hybrid_state, run.final_master_support, run.master_solve_trace, run.column_append_trace and certification. The original inputs are in [conditioning_v2/inputs](../code/conditioning/experiments/conditioning_v2/inputs/). Timings exclude loading, serialization and independent validation.

## Reproduction

Install the pinned dependencies in the [package instructions](../README.md). From this directory, check every saved result without invoking a solver.

    python3 -B verify.py

To collect a fresh set in a new directory outside the archive, choose an unused path in place of NEW_FOLDER and use the same path throughout.

    python3 -B run.py --plan NEW_FOLDER
    python3 -B run.py --run NEW_FOLDER
    python3 -B verify.py NEW_FOLDER --write
    python3 -B verify.py NEW_FOLDER

The last two commands create and recheck the summaries. The supplied study is never overwritten. Timings and floating-point traces may vary across systems.
