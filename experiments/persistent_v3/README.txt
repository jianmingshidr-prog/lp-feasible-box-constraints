PERSISTENT MASTER AND INTRINSIC PRICING STUDY v3

This directory is a new development study. It does not alter or replace any
v1.0.0 or v1.1.0 observations, implementations, protocols, or published data.

METHODS
H / persistent_affine: the frozen guarded affine pricing calculation with a
persistent restricted master.
D / persistent_dual: the same persistent master, phase I, tolerances, pool
retention, and safeguard, with all support and geometric work disabled.
I / persistent_intrinsic: the same persistent master and safeguard, selecting
the reduced cost with smallest Euclidean norm subject to active equations.
N / lp_newton: the unchanged solver and instrumentation from matched_v2.
L / direct_highs: a direct scipy.optimize.linprog highs-ds solve.

The optional persistent_direct mode implements the Euclidean active-row
multiplier formula; it is tested for correctness but is NOT a measured
primary method. Its multiplier norm depends on the row coordinates.

PERSISTENT MASTER
SciPy 1.18.1 exposes its bundled HiGHS 1.12.0 library through the private
scipy.optimize._highspy._core._Highs API. This dependency and its private API
must be version-pinned for reproduction; standalone highspy is not installed.
The existing interpreter has NumPy 2.3.5 available; benchmark.py locates the
frozen local SciPy dependency. Run Python with -B; code also disables bytecode
writes before importing old files.

The master caches AV and objective columns, appends a new column with addCol,
and retains HiGHS' valid simplex basis. It never removes a pool column. Primal
simplex (strategy=4) is fixed before measurements because a new column at zero
preserves the previous primal basic point. After the initial solve, HiGHS
uses the retained basis without a cold presolve. Model creation, basis reuse,
and in-memory histories are timed. All method totals include initialization.
Thus this is an assessed new implementation, not an isolated timing claim
that every difference from v1.1.0 comes solely from warm starts.

Primary API documentation consulted:
https://ergo-code.github.io/HiGHS/stable/guide/further/
https://ergo-code.github.io/HiGHS/stable/options/definitions/
The installed API was additionally checked by a one-row column-addition test:
the basis remains valid after addCol and the next solve performs one pivot.

INTRINSIC RULE AND ITS LIMITS
R is an orthonormal basis for range(A^T), computed once by SVD and included
in the total time for I. With accepted incumbent x0, support S, W=S-x0*1^T,
T=W^T R, and z0=R^T c, compute z=z0+T^dagger(W^T c-T z0), d=c-Rz.
This minimizes ||d|| over q=Rz satisfying the active equations. The exact
selection is invariant under invertible row transformations and redundant
rows with the same row space; it is not a variable-scaling-invariant norm.
It is not claimed to introduce a new general norm-selection principle.

Numerical row-rank threshold is eps*max(m,n)*sigma_max; the active least-squares
cutoff is 1e-12. Support preservation/rank and active-equation residual checks
trigger full-pool dual pricing on unreliable calculations. Inactive columns
can still invalidate an active-equation dual pair; repeated candidates or
zero improvement invoke the same safeguard as H. No floating-point row
invariance or general accuracy guarantee follows from the exact formula.

The I upper expression gamma+max_B d^T(x-x0) is an exact bound only with an
exactly feasible x0 and exact row-space arithmetic. Its computed value is a
floating-point surrogate; approximate feasibility is checked during solving
and all terminal points undergo post-run objective/equality/bound checks.
This study does not repair arbitrary ill-conditioned master solves.

FROZEN DESIGN
prepare writes protocol.json and all source/input/reference hashes before the
first measured observation. The primary suite contains all 60 saved inputs,
including all 20 larger FHYZ inputs, and five methods per input: 300 attempts
with 60-second wall budgets. Cyclic method order places each method in each
position exactly 12 times. The same three first-seed cases selected in v1.1.0
receive 180-second sensitivity attempts for every method: another 15 attempts.
These are fresh solves, not continuations of the primary state.

There is one primary observation per method/input. No repeatability or
confidence-interval claim is made. All methods run serially on one solver/BLAS
thread; no other timed worker should run concurrently. Input loading,
external validation, and serialization are excluded; setup, phase I, the I
row-space SVD, and in-memory recording are included in total CPU/wall time.
Warmup uses only a fixed two-variable example. No benchmark-derived tuning
or method selection is performed during the frozen study.

ACCURACY AND RECORDS
Successful completion requires a normal return and relative reference gap,
scaled equality residual, and bound violation each <=1e-7. References are the
same saved direct-HiGHS objectives, not independent conditioning certificates.
For the designed family an additional analytic objective is
sum_blocks(c[0]+c[2]+max(c[1],c[3])). It agrees with all 15 saved references
within 6.08e-16 relative error. Failures/timeouts are retained, not counted as
fast successes. The final incumbent may be useful but is not promoted to a
successful solve by postchecks alone.

Each runs/*.json record retains timing, status, terminal point, final support,
master/pool/support/safeguard histories as available, simplex pivot counts,
and basis-validity events. Full intermediate hybrid support vectors are not
logged. LP-Newton retains its existing completed-projection recording scope.
attempts.jsonl preserves starts and finishes. sessions/ records environment
and source hashes. all_run_summary.csv and summary.json are derived records.

COMMANDS (from this directory, using the configured numerical Python)
  python -B smoke.py
  python -B driver.py prepare
  python -B driver.py run
  python -B driver.py summarize

run resumes missing attempts only, verifies frozen hashes, and never overwrites
an existing attempt. --max-attempts and --max-wall permit bounded session chunks;
the latter stops between attempts. To rerun a study use a separate new study
directory/protocol, not deletion or replacement of the saved observations.

LEGACY TIMEOUT MESSAGE
The unchanged benchmark.py deadline helper uses the literal error text
"60-second wall time limit". That text can also appear in a sensitivity
record whose actual deadline was 180 seconds. The operative budget is the
record's wall_limit_s/protocol limit_s field, not this inherited message.
For example, the selected (100,500) pure-dual sensitivity attempt stopped
after 180.024 wall seconds under wall_limit_s=180.0. The raw message, measured
time, source code, and frozen protocol are retained without alteration.
