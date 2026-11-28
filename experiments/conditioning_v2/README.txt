CONTROLLED CONDITIONING DIAGNOSTICS, V2

This new study is separate from every v1.0.0 timing and diagnostic record.
No earlier solver source, input, or output is overwritten.

DESIGN

There are 45 instances: one canonical control, nine near-dependent row
representations, four row-scaled representations, and one redundant-row
representation at each dimension n=4,16,40. The constraint matrices have
2 rows per 4-variable block, except for redundant systems with 4 rows per
block. The exact rank is n/2 in every case. Thus the redundant systems have
m=n but still have positive-dimensional feasible sets.

Each canonical block has equations
  x0+x1+x2+x3 = 3/2,
  x1-x2+2*x3 = 3/4,
and objective (1,2,-1,1/2)^T x with bounds [0,1]^4. Block j's cost is
multiplied by the positive dyadic weight 1+j/16. The optimum is attained at
(3/4,3/4,0,0), with objective 9/4 times the block weight. A strictly interior
witness is (5/8,5/8,1/8,1/8). For any equality-feasible point, substitution
gives objective 9/4-x2-(5/2)x3 times the block weight.

Near dependence replaces the second equation by the first plus 2^(-k)
times the second, for k=0,10,20,26,30,34,40,46,50. Row scaling multiplies
the first row by 2^e and the second by 2^(-e), for e=10,20,30,40. Right-hand
sides receive identical transforms. Redundant systems add 2*r1 and -r2.
These changes preserve the LP exactly, as checked against the actual
binary64 arrays, not merely against an intended real-arithmetic formula.
Canonical controls are separately solved inputs. No additional row
preprocessing or known recovery transformation is applied to the raw inputs;
each method retains its unchanged solver-internal processing.

EXACT INDEPENDENT REFERENCES

Every input has a certificate containing exact rational optimum coordinates,
a strictly interior witness, dual multipliers, the box-dual residual, and
forward and recovery row transformations. The generator converts every
actual stored binary64 coefficient to Fraction and verifies primal
feasibility, bounds, and equality of primal objective and box-dual bound.
It also verifies that the binary64 inputs equal the intended dyadic
construction and that both row-transform identities hold exactly. No LP
solver is used to construct or validate the optimum reference.

The bound is c^T x <= pi^T b + sum_j max(l_j*d_j,u_j*d_j), where
  d = c-A^T*pi.
The supplied x* attains this bound exactly. This is a complete optimality
certificate even if floating-point rank estimates drop or rows are exactly
redundant.

EXECUTION AND ACCURACY

The study uses the same run_method API as the matched study: guarded hybrid,
pure dual pricing with geometry disabled, and the unchanged LP-Newton
algorithm. Runs are sequential, with a ten-second diagnostic wall limit and
one attempt per method/input. Method order rotates. Timings are retained for
provenance and are not used for comparative speed claims. Original solver
statuses and all terminal points are retained.

After each run, all dot products are reevaluated as exact Fractions of the
actual binary64 input and returned coordinates. We save the objective error,
original global equality residual, per-row residuals normalized by row and
right-hand-side magnitudes, canonical-coordinate residuals, and bound errors.
The known recovery transform maps the original residuals exactly to the
canonical residuals. This detects lost small or nearly dependent equations
that a single global scale can hide.

Independent successful completion means a normal algorithm return and all
of the following at most 1e-7:
  abs(objective-optimum)/(1+abs(optimum));
  max_i abs((Acanonical*x-bcanonical)_i)/(1+abs(bcanonical_i));
  maximum bound violation.
A returned point satisfying these checks after a timeout or numerical stop
is not relabeled a successful run. Normal returns failing these independent
checks remain explicit. The standard matched-driver acceptance already
compares with the exact optimum but uses the original globally scaled
residual; its status is retained separately.

REPRODUCTION

Requires the same Python/NumPy/SciPy environment as the matched study. From
this directory:
  python3 conditioning_study.py generate
  python3 conditioning_study.py run
  python3 summarize_conditioning.py

Generation performs no LP solves. Run imports ../matched_v2/matched_driver.py
and the two frozen ../benchmark.py and ../supplementary_hybrid.py sources.
The matched-driver lock serializes method calls across processes. Do not
run this diagnostic study concurrently with the matched timing experiment.
A restarted run skips completed records and verifies frozen source hashes.
The summarizer validates all saved certificates and returned-point checks,
then produces summary.json, per_instance.csv, manuscript_table.tex,
results_summary.txt, and validation.json. It never calls a solver.

SCOPE

These are controlled, small, structured instances with tractable independent
certificates. They diagnose representation sensitivity and do not establish
general numerical robustness, general LP performance, or a universal
conditioning remedy. No failed raw result is replaced by a successful solve
of a different row representation.
