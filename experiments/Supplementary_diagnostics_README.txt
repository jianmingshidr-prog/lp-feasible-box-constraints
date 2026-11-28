Supplementary per-instance diagnostics for Reviewer 2 and the editor

Scope and provenance
  These are separately executed diagnostic runs on the same 60 saved instances.
  They do not reconstruct missing data from the old timed runs. The original
  benchmark.py and results_full.csv/json are unchanged and hash-checked.
  Diagnostic elapsed times are not used for comparative timing claims.

  supplementary_hybrid.py adds geometric validity guards and instrumentation;
  its trajectories may therefore differ from the frozen timing implementation.
  replay_newton.py imports the frozen LP-Newton solver unchanged and records
  each completed projection. The two diagnostic series may run concurrently.
  Each attempted diagnostic run uses the stated 60-second wall limit. Checks
  occur at algorithm/LP boundaries, so a call or checkpoint can slightly overrun.

Files
  supplementary_hybrid/<instance_id>.json: full HiGHS reference vector and
    objective; hybrid returned vector or last feasible incumbent; all counters;
    full master, compressed-support and safeguard-entry traces; rank(A), rank
    tolerance, extreme singular values, row condition number and nullity.
  supplementary_hybrid.json/.csv: combined records and compact per-instance
    table. CSV links to the full vector/history record.
  supplementary_newton.json/.csv: full returned vectors or latest completed
    projections, objectives, Newton iteration counts and projection supports.
  supplementary_hybrid_metadata.json and supplementary_newton_metadata.json:
    exact definitions, source hashes, thresholds and execution provenance.
  supplementary_hybrid_smoke.json: eight small solver checks, including row
    scaling by 1e-6 and 1e6 and rows separated by 1e-8 perturbations; explicit
    duplicate-support, zero-direction and invalid-orientation rejection tests.
  validate_supplementary.py and supplementary_validation_report.json:
    validation of all vectors, objectives, input/source hashes, rank values,
    iteration/call/set counts, accuracy and available analytic optima.

Meaning of the requested counts
  algorithm3_iterations: number of entered outer cycles, including a final
    certificate cycle or an unfinished cycle when the run stops.
  algorithm4_calls: number of entries into the dual safeguard. One invocation
    can add several columns or return a certificate without adding any column.
    This count is not interchangeable with dual_additions.
  cumulative pool: all retained generated box vertices. No column is discarded.
  positive-weight support: pool columns whose restricted-master weight exceeds
    1e-11, measured after every accepted master solution.
  compressed support: the candidate affinely independent active set, measured
    at each outer cycle, with any triggered guards recorded alongside it.
  last_compressed_support_size may precede subsequent dual master solves;
    final_positive_weight_support_size describes the most recent accepted master.
  master_solves_attempted includes a solve that fails or hits the time limit;
    master_solves_completed counts accepted feasible master solutions.

Solutions and unsuccessful runs
  The direct HiGHS reference supplies a full numerical optimal solution and
  objective for every instance. A hybrid solution is labeled optimal only when
  its computed stopping certificate and final feasibility/objective checks
  against the reference pass. Independent closed-form objective checks are
  additionally available for the designed family. On a timeout
  or numerical failure, the last accepted feasible incumbent is saved; it is
  not called optimal. A failed LP-Newton run may retain its latest completed
  projection, which satisfies the box bounds but can violate Ax=b. Its role and
  measured equality residual are explicit. Missing points are never fabricated.

Safeguards in the hybrid diagnostic implementation
  Compression must preserve weight sum/nonnegativity and the equality/objective
  values to documented tolerances before the compressed support is used.
  A fresh SVD of [A*S;1], after nonsingular row scaling, tests numerical rank.
  Affine differences are formed as M*(S_j-S_0), cancelling the reference point
  before subtraction. Rank loss, nonfinite arithmetic, loss of orthogonality,
  a near-zero direction or invalid last-coordinate orientation bypass geometric
  pricing and enter the full-pool dual safeguard. A zero direction never
  certifies optimality. Inconsistent objective upper bounds are rejected.
  The actual incumbent remains the accepted full-pool master solution.

Reproduction
  python supplementary_hybrid.py --smoke
  python supplementary_hybrid.py
  python replay_newton.py
  python validate_supplementary.py

  A completed instance file is skipped on resumption. Hybrid partial progress is
  atomically checkpointed at solver/iteration boundaries roughly every five
  seconds and on exit. Partial files are distinguished from terminal records.
  If execution is interrupted, rerun the same frozen diagnostic script; an
  unfinished instance is rerun and existing terminal records remain unchanged.

Independent near-dependent stress finding
  Agreement with the same floating-point LP solver is not an independent proof
  of accuracy. The eight initial small checks establish agreement with the
  shared HiGHS reference, not eight independent accuracy confirmations. The
  near-dependent-row case returns approximately 2.4 in both implementations;
  exact rational analysis of the actual binary64 input gives the optimum
  2.299999991118216. Thus this raw stress outcome is an accuracy failure despite
  passing the original residual and shared-reference checks. It is preserved.
  A separately executed, explicitly preconditioned row-difference variant
  recovers the analytic optimum; it does not replace the failed original case.
  Geometric guards alone cannot repair tolerance loss inside the LP solver.
  See stress_independent_check.py and stress_independent_validation.json/.txt.

Parallel diagnostic shard
  To reduce waiting time, replay_hybrid_m100_shard.py imports the unchanged
  guarded solver and handles the final ten FHYZ (100,500) cases in a separate
  directory. Only fully written terminal records are atomically linked into
  the main result directory; the serial driver skips those records. Main and
  shard source hashes and merge events are retained. Any rare overlapping
  attempts remain available rather than being silently discarded. These runs
  supply diagnostic counts and vectors only, never comparative timings.

Complete validation/reproduction commands (from this directory)
  python supplementary_hybrid.py --smoke
  python supplementary_hybrid.py > supplementary_hybrid.log 2>&1
  python replay_newton.py > supplementary_newton_run.log 2>&1
  python stress_independent_check.py
  python validate_results.py
  python validate_supplementary.py

  The optional acceleration command, in a second terminal after the main
  supplementary hybrid driver has created its metadata, is:
  python replay_hybrid_m100_shard.py > supplementary_hybrid_m100_shard.log 2>&1

  It is unnecessary for serial reproduction. Parallel diagnostics were used
  only to reduce waiting time. Their elapsed times are explicitly excluded
  from the original comparative timing tables. The source hashes and merge
  events in supplementary_hybrid_shard_metadata.json and
  supplementary_hybrid_shard_events.json record this execution choice.
  Do not rerun benchmark.py merely to generate these supplementary reports;
  the frozen original timing dataset is preserved separately.

Validated diagnostic outcomes (separate from original timing outcomes)
  Guarded hybrid: 35 completed runs and 25 time limits. Every run has a saved
  feasible incumbent vector; the 25 time-limit incumbents are not claimed
  optimal. There are 1,108 actual dual-safeguard invocations across the 60 runs.
  No geometric validity guard triggers on the 60 main instances; guard branches
  are exercised by the separately documented stress/fault-injection tests.
  LP-Newton: 56 successful runs, 3 numerical failures and 1 time limit, with
  all 60 returned/latest-projection vectors saved. All 60 satisfy box bounds;
  57 satisfy the stated scaled equality tolerance. Failed projection points
  retain their explicit non-solution role even if a residual happens to pass.
  All 60 direct reference vectors are saved. Every coefficient matrix has full
  row rank; reported row condition numbers range from 1 to approximately 31.53.
  Original timing/source hashes remain unchanged. All ten parallel-shard
  terminal records were selected without duplicate attempts, and no partial
  checkpoint files remain in the final output directories.
