REFERENCE-FREE EXACT CERTIFICATION AND GENERIC PREPROCESSING, V3

This is a new study. Every previous source, input and numerical observation
remains unchanged. No data in this directory is a correction or replacement
of a v1.0.0/v1.1.0 solver outcome.

STAGE 1: SAVED-CANDIDATE CERTIFICATION (COMPLETE)

The question is whether exact algebra can reconstruct and verify a feasible
point and objective enclosure from an existing floating-point output without
knowing the optimum or a conditioning transformation. The algorithm uses the
actual stored binary64 A,b,c,l,u and a strict whitelist of saved primal/dual
fields. Sanitized records exclude known objectives, certificates, independent
checks and stored row transforms. No LP solver is called.

PROTOCOL_PRESET.txt fixes the repair sequence and dual recovery. protocol.json
was frozen before any new certification outcome, with original input/record,
sanitized-input and implementation hashes. Existing conditioning results were
already known during development: this is not a held-out or blind benchmark.

Exact rational RREF of [A|b] yields Cx=d and a row-combination witness. The
primal routine checks the original point, then a fixed near-bound repair,
then an equality-only repair, stopping at the first exactly feasible point.
Neither construction nor primal selection uses objective coefficients. An
already exactly feasible suboptimal point is deliberately left unchanged.
The dual routine checks a fixed finite list of supplied/recovered multipliers
and a zero fallback, using the exact box bound in original row coordinates.
There is no active-set optimization, pivot search or hidden LP solve.

Each feasible artifact contains rational x and pi, exact objective lower
and upper bounds, and their gap. An independent verifier checks original
equalities, bounds and the box-dual expression directly; it need not trust
the RREF or know an optimal value. gap=0 proves exact optimality. A positive
gap is accepted only when <=1e-7*(1+abs(lower)); this is an explicit objective
enclosure, not an error measured against a known optimum. Larger gaps remain
open. The existing known optima are read only after outcomes.json is frozen,
for a separate truth-validation stage.

Observed exact-optimal artifacts: H 40/45, D 39/45, N 37/45.
Unchanged exact-optimal points: H 9, D 10, N 0.
Reconstructed exact-optimal points: H 31, D 29, N 37.
Remaining outcomes: H 1 feasible/open gap and 4 failed repairs;
D 2 feasible/open gaps and 4 failed repairs;
N 3 feasible/open gaps and 5 absent candidates.
No positive bounded-gap success occurs in this dataset.

Every one of 122 feasible-bound artifacts passes independent exact checking
and encloses the withheld optimum. There are 116 zero-gap artifacts. The
45 exact RREF systems reduce to one system at each of the three dimensions.
N's certified count includes three repaired points from original numerical
stops; these are new postprocessing outputs, never original solver successes.
Successful repairs can change coordinates by about 0.25 and must not be
described as mere rounding corrections or certification of the original x.

FILES AND REPRODUCTION

  python3 -B -m unittest -v test_certifier.py
  python3 -B audit.py prepare
  python3 -B audit.py run
  python3 -B validate.py
  python3 -B summarize.py

Nine structural tests cover exact row invariance/witnesses, infeasible
systems, objective-independent repair, fixed repair fallback, open-gap
rejection of a feasible suboptimal point, arbitrary valid dual bounds,
missing/nonfinite points and redundant-row multiplier mapping.

records/ contains all immutable raw certification attempts, sanitized/
the permitted inputs, canonical/ the exact row reductions, attempts.jsonl
append-only start/finish events, outcomes.json frozen hashes and totals,
validation.json independent checks and withheld-truth cross-tabulation,
per_instance.csv the compact index, and summary.json manuscript-ready totals.
The summary generator only reads saved artifacts and executes no solver.
Exact preprocessing and postprocessor costs are uncontrolled diagnostics,
not a speed comparison. No claim is made that exact RREF scales well.

STAGE 2: GENERIC EXACT-RREF PREPROCESSING AND FRESH SOLVES (COMPLETED)

NORMALIZED_SOLVE_PRESET.txt specifies 135 fresh H/D/N attempts on the same
45 inputs after generic RREF preprocessing from A,b alone. There is no
stored canonical transformation or known optimum in preprocessing, solving,
or certification. normalized_runner.py uses the frozen solver functions and
the existing D geometry-disabled hook. Its recorder reference is None and
there is no known-reference objective acceptance. Final certificates are
checked against the original LP, not only the normalized representation.

The second protocol is already frozen at normalized_solve_v1/protocol.json.
No fresh normalized solve was started at preparation. Coordinate execution
with other timing workers before running the following commands:

  # Only in a fresh extracted release, create the untracked coordination lock.
  # It contains no scientific data; existing lock files need no change.
  test -e ../matched_v2/serial_execution.lock || touch ../matched_v2/serial_execution.lock
  python3 -B normalized_runner.py run
  python3 -B normalized_runner.py validate
  python3 -B summarize.py --normalized

Stage-2 records live in normalized_solve_v1/records/. Each has raw_solver
(unaltered completion status, fresh terminal vector and diagnostic costs)
and postsolve (the reference-free certifier result). preprocessing/ contains
RREF/row-witness data, the actual normalized binary64 arrays, roundtrip_exact,
and separate preprocessing wall/CPU time per original input. If conversion
is inexact it is disclosed; only original-input certificates can be accepted.
The stage-2 outcomes/validation/summary files contain all 135 completed
attempts. Independent original-input verification passed for all 135 exact
artifacts. H and D each have 15 unchanged plus 30 reconstructed exact points;
N has 0 unchanged plus 45 reconstructed exact points. All 45 reductions are
exactly representable in binary64. Maximum coordinate repairs are 7.77e-16
(H), 6.99e-15 (D), and 9.88e-13 (N). There are no open gaps or rejections in
this fixed stage. This is evidence on 45 representations of only three LPs.
execution_context.json records environment and diagnostic stage costs.
The preprocessing, solver, and postprocessing times are diagnostic only;
this stage is not a controlled timing comparison.

SCOPE

The algebraic certificate is valid independently of representation once
verified against the original rational input. Successful recovery by this
particular fixed procedure is not guaranteed. Exact elimination may have
large bit complexity and poor scalability. This study reuses 45 structured
representations of three LPs and establishes neither general-purpose solver
performance nor an advantage of geometric pricing over pure dual pricing.

GENERIC OPERATIONAL CLI (NOT LIMITED TO THE STORED BENCHMARK)

solve_certified.py accepts an arbitrary NPZ containing finite float64 arrays
A (m,n), b (m,), and c,l,u (n,). It solves max c^T x subject to A x=b and
l<=x<=u, using H, D or N after generic exact RREF preprocessing. It accepts
no reference objective, known optimum, stored candidate or supplied recovery
map. Examples (run only after coordinating with any timing experiment):

  python3 -B solve_certified.py my_lp.npz --method H --output my_result.json
  python3 -B solve_certified.py my_lp.npz --method D --wall-limit 30
  python3 -B solve_certified.py my_lp.npz --method N --wall-limit 30

The default ten-second wall limit applies only to the floating-point solver
call and is an operational choice, not a mathematical complexity guarantee.
The CLI changes the normalized wrapper's runtime limit parameter, never its
source. Input/output files are not overwritten. A temporary advisory lock
serializes simultaneous CLI solver calls without altering the release files.

accepted_exact is true only after an independent checker verifies exact
original-input equalities, every bound, the original-row dual box bound and
a zero objective gap. It refers to the rational point in the certificate.
accepted_original_solver_point additionally requires an unchanged point and
normal solver completion. Reconstructed or retained points after a solver
stop receive distinct result_kind labels and leave raw_solver.solver_status
unchanged. A nonzero gap never receives an exact-success label. Missing
candidates, failed repairs and other unresolved failures remain explicit.
When H or D supplies a normalized restricted-master dual, the CLI maps its
row components through the exact RREF witness pi_original=T^T*pi_normalized,
excluding the convexity multiplier. The resulting bound is checked on the
original input. No additional optimization is performed. The frozen 135-run
study above deliberately used its prespecified terminal-vector-only
recovery and is unaffected by this operational-wrapper enhancement.

Inconsistent equality systems can be certified by a separately checked exact
witness y^T A=0, y^T b=1. A numerical report of box infeasibility without such
a certificate is only an uncertified failure. The tool does not promise to
certify every infeasible LP or recover an optimum from every candidate.
Exact preprocessing/repair may be expensive or materially change the point.

This generic wrapper is outside the frozen fixed-suite protocols. The final
cli_smoke_v2/ checks cover three additional small inputs with all H/D/N modes,
plus an inconsistent-equality case requiring no floating-point solver call.
H/D each return unchanged exact certificates on the two feasible inputs.
N returns the same optimal vertices but only independently verified open-gap
enclosures (gap 1) because this fixed recovery has no interior stationarity
equations and no returned master dual. Thus the smoke check does not claim
universal certificate recovery. All three modes reject the bounds-infeasible
input without false acceptance or an unsupported infeasibility certificate.
The inconsistent-equality case yields an exactly checked y^T A=0, y^T b=1.
validation.json PASS means artifact validity and no false acceptance; it
does not mean every feasible smoke input received an optimality certificate.

cli_smoke_v1/ retains the first H smoke output and original wrapper/harness:
it honestly returned an open gap before the available returned-dual mapping
was added. It is a one-call development observation, not a complete second
benchmark. All nine final CLI calls, this earlier call, and the algebra-only
witness check remain separate from the frozen 135+135 studies.
