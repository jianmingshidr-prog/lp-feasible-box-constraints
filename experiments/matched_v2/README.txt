MATCHED GEOMETRY ABLATION AND LP-NEWTON COMPARISON

This directory contains a new study. It does not overwrite or reinterpret
v1.0.0 timing or diagnostic observations. protocol.json fixes the cases,
method orders, time budgets and source hashes before the first measured run.

Methods
-------
guarded_hybrid calls supplementary_hybrid.guarded_hybrid unchanged.
pure_dual calls that same function with only geometric_direction replaced
by a hook returning None: support compression, rank checks, affine solves,
and geometric candidates/certificates are skipped. The identical phase-I LP,
threshold decomposition, restricted-master solves and dual loop are retained.
Its safeguard entries are labeled geometry_disabled, not numerical guards.
lp_newton calls benchmark.lp_newton unchanged, wrapping completed Wolfe
projections to save terminal points and support information on failure.
No phase-I LP is artificially added to LP-Newton.

Protocol
--------
Primary: all 60 saved v1.0.0 inputs, three methods, one 60-second attempt each.
Repeated timings: first seed 20261128 in FHYZ (10,200), Signed (10,40),
(20,80), (30,120), and Degenerate (10,40), (20,80), two additional attempts.
Each method occupies first/middle/last order once across the three trials.
Sensitivity: first seed in FHYZ (50,350), (100,500), and Degenerate (30,120),
all three methods at 180 seconds. Total: 225 prespecified attempts.
These selections are fixed before observing the new results.

All measured methods run serially with one solver/BLAS thread. A shared
process lock covers the entire study, so conditioning runs using the same
API cannot overlap it. Imports and a small known-optimum warmup precede the
measurements. The timed region includes algorithm setup, required method
initialization, phase I for the two column-generation methods, and in-memory
instrumentation. It excludes input loading, reference computation, accuracy
validation and JSON serialization. Arrays retained for projection records
are converted to lists after timing. Both wall and process CPU time are saved.
Component times can be nested and must not be added indiscriminately.

Acceptance and records
----------------------
solver_status records algorithm completion, time limit or numerical failure.
status additionally records accuracy_failure when a completed output fails
one of the 1e-7 objective/equality/bound checks. A failed status is preserved
even when the latest point passes a later check. Interrupted column-generation
points are incumbents, and failed Newton projections need not satisfy Ax=b.
The full final vector is saved whenever available.

The primary objective reference is the saved direct HiGHS value; it shares
a solver component with the restricted masters. Degenerate cases additionally
use the analytic optimum sum(c0+c2+max(c1,c3)) over positive-cost four-variable
blocks with equality x0-2*x1+x2-2*x3=0. This primary study does not replace the
separate independently certified conditioning study.

Scalar master, support, safeguard, LP and Newton histories are retained.
All box-oracle calls are counted, including those in interrupted projections.
Wolfe major/minor counts refer only to completed projections; partial failed
projection counts are not inferred. Final positive master supports and all
completed Newton projection vectors, support vertices and weights are saved.
Intermediate full hybrid supports/vectors are not logged at every iteration.

Reproduction
------------
Use Python with the same NumPy/SciPy environment recorded in sessions/.
The two frozen solver modules remain in the parent experiments/ directory.

  python3 matched_driver.py prepare
  python3 matched_driver.py run
  python3 summarize_validate.py

prepare refuses source changes after the protocol is frozen. Completed
per-run JSON files in runs/ are immutable and skipped on resumption. The
append-only attempts.jsonl retains starts and finishes; an interrupted
attempt lacking its final JSON may be restarted and remains visible there.
Each invocation saves its own environment/session record. run.log is a
human-readable progress log when stdout is redirected by the caller.

summarize_validate.py runs no solver. It recomputes vector metrics, verifies
input/source/protocol hashes, checks counts and final support reconstructions,
and produces summary.json, validation.json, CSV tables and Results_summary.txt.
Use --allow-partial only for progress inspection; files are then prefixed
partial_ and cannot be confused with the complete study.

Timing medians by method are conditional on that method's successful cases.
Paired H/D ratios use common successes only. Repeated min/median/max values
are descriptive observations, not confidence intervals. The three-case
budget sensitivity cannot establish eventual completion for every timeout.
