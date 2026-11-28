R2 numerical experiments: LP-Feasible hybrid and LP-Newton

These are newly written Python prototypes. They do not reproduce the unprovided
MATLAB implementation that produced the R1 table, and those old timings are not
used. The retained-pool and dual-safeguard revision materially changes the
original degeneracy routine.

Reproduction
  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
  .venv/bin/python benchmark.py --suite smoke
  .venv/bin/python benchmark.py --suite full
  .venv/bin/python summarize.py

benchmark.py prepends .deps when present; this is the local installation used
for the recorded run. A fresh virtual environment does not need .deps.

Algorithms
  hybrid: explicit Phase I min sum(r+ + r-) subject to
    A x + r+ - r- = b, l <= x <= u, r+,r- >= 0;
    threshold decomposition of the resulting feasible point;
    restricted master LP solved by HiGHS dual simplex; affine pricing on its
    positive support; retain all generated box vertices; dual pricing whenever
    an affine-priced vertex repeats or fails to give strict progress.
  lp_newton: true Wolfe major/minor cycles with affine least-squares minimizers;
    coordinate-sign box oracle; warm-start support between Newton iterations.
    In floating point the next upper bound comes from the box support function,
    which agrees with the Newton hyperplane intersection for an exact projection.
  highs_ds: a direct bounded LP solve, serving as a reference and timing baseline.

HiGHS is also used inside the hybrid; the comparison is between these prototypes,
not an independent implementation comparison or evidence of superiority over
production LP solvers. None of these timings establishes polynomial complexity.

Data
  fhyz2009: A_ij ~ U[0,1], c_j ~ U[-1/2,1/2], xhat_j ~ U[0,10],
    b=A*xhat, l=0, u=10. This is the generator in Fujishige et al. (2009),
    Section 4, p.201. Three of their dimension pairs are tested:
    (m,n)=(10,200),(50,350),(100,500), ten seeds each. This is a subset of
    their 3 by 3 grid, not a complete replication of the 2009 experiment.
  dense_feasible: A, c, xhat have independent U[-1,1] entries,
    b=A*xhat, l=-1, u=1; five seeds at (10,40),(20,80),(30,120).
  designed_degenerate: n=4m; each row has disjoint block [1,-2,1,-2];
    b=0, l=0, u=1; c_j ~ U[.5,1.5]; same three dimensions, five seeds.
    Zero is feasible. From x=0, the all-upper geometric candidate yields no
    feasible progress. The timed Phase I solver may choose another feasible
    point; actual safeguard and zero-gain counts are recorded rather than
    assuming every instance starts at zero.
  Seeds are 20261128+j with j=0,...,9 or j=0,...,4. NumPy default_rng (PCG64).
  Generated inputs are saved in instances/*.npz. The final source bundle
  includes exactly the 60 inputs listed in instance_manifest.json; extra
  local smoke-test inputs are excluded. Generation is excluded from
  timings. This same instance is supplied to all three methods.

Measurement and validation
  One timed solve per method per generated instance; mean and sample standard
  deviation therefore describe variation within each size/family group, not
  repeated timing noise. Seed lists are reused across groups. Sample standard
  deviation is null/blank when only one run succeeds, since it is undefined.
  CPU seconds=time.process_time; wall seconds=time.perf_counter.
  Initialization, support decomposition, pricing and master solves are included
  in hybrid time. Library imports and generation are excluded. Both algorithms
  are warmed up through the verification suite and their execution order
  alternates with the seed. BLAS and HiGHS are set to one thread.
  The objective and equality tolerances in final validation are 1e-7 after
  division by (1+|reference objective|) and (1+||b||_infinity), respectively;
  maximum absolute box violation must be <=1e-7. Every master solution is
  additionally checked for feasibility. All attempted solver failures are kept.
  Upper-bound objective stopping: hybrid 1e-8*(1+|current objective|).
  Wolfe gap: max(1e-10*(1+||z||^2),
    100*eps*(1+||z||)*(1+||p||+||q||+||M||_F*||x||)), or residual <=1e-10*(1+||q||_infinity).
  Newton stopping: projected residual <=1e-8*(1+||q||_infinity).
  Restricted LP primal/dual feasibility tolerance: 1e-9.
  A uniform 60-second wall limit applies to both prototypes on every instance.
  Checks occur inside the iteration loops and remaining time is passed to
  restricted LP solves; a long linear-algebra call may slightly overrun the cap.
  Major/minor/outer limits are also explicit in benchmark.py.

Files
  benchmark.py: generators, algorithms, correctness checks and timed runner.
  verification.json: 50 method-case checks, plus infeasible Phase I assertion.
  results_full.csv/json: all attempts including failures.
  histories_full.json: available objective/pool or Newton projection histories;
    the first 20 instances lost detailed histories on execution interruption,
    as documented in interruption.json. Their raw result rows and intermediate
    feasibility maxima were saved and are preserved unchanged.
  summary.csv/json, timing_table.tex: generated from final raw results.
  environment.json: runtime versions, platform, timing policy, source SHA-256.
  development/: preliminary outputs retained for provenance (local workspace
    only; excluded from the final source bundle).

References
  Fujishige, Hayashi, Yamashita and Zimmermann, Zonotopes and the LP-Newton
  method, Optimization and Engineering 10 (2009), 193-205.
  https://doi.org/10.1007/s11081-008-9067-x
  SciPy linprog official API and dual-marginal documentation:
  https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html

Execution interruption and resumption
  The original run was externally interrupted after 20 complete instances. Its
  process was confirmed absent before starting resume.py, which imports the
  unchanged benchmark.py and skips saved solver records. The interrupted 21st
  instance was rerun completely; its partial prior attempt remains in
  run_interrupted.log and is not included in the final table. All remaining
  results are checkpointed after each solver. See interruption.json and
  environment.json for provenance and source hashes. The timed solvers,
  generators, seeds, tolerances and time limits did not change on resumption.
  validate_results.py checks the 180 final records, source hash, accuracy,
  available histories, and the independent designed-family optimum formula;
  its outputs are validation_report.json and instance_manifest.json.

Validated final outcome
  60 instances, 180 unique solver attempts: hybrid 36 completed and 24 time
  limits; LP-Newton 56 completed, 2 time limits and 2 numerical failures;
  direct HiGHS 60 completed. Failed attempts are not assigned successful-run
  timing medians. Every completed run passes the stated accuracy checks.
  The 41 successful outputs on the designed family agree with its independent
  closed-form optimum to relative error at most 2.57e-13. These results do not
  show a speed advantage for the revised LP-Feasible prototype.
