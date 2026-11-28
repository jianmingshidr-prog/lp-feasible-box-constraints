Numerical data and code for
An LP-Feasible Method with Finite Termination for Linear Programming
with Box Constraints
Yuki Matsuno and Jianming Shi

Scope
-----
This package makes the detailed numerical evidence available separately from
the manuscript and reviewer response. It contains the saved inputs, original
timing records, separately observed diagnostic vectors and traces, algorithm
implementations, and verification records. No experiment was rerun to prepare
this package. The 169 scientific files under experiments/ are byte-identical
to the validated source files used to prepare the response.

The code implements newly written Python prototypes. It does not reproduce
unavailable historical MATLAB programs. The retained-pool and dual-safeguard
algorithm materially changes the original degeneracy routine. HiGHS is used
both inside LP-Feasible and as a direct reference, so shared-solver agreement
alone is not independent validation of numerical accuracy.

Contents and actual outcomes
---------------------------
There are 60 inputs: 30 FHYZ random cases, 15 signed dense cases, and 15 designed
degenerate cases. The FHYZ dimensions are (10,200), (50,350), and (100,500),
with ten seeds each. The other families use (10,40), (20,80), and (30,120),
with five seeds each. Exactly the 60 saved NPZ inputs listed in
experiments/instance_manifest.json are included.

The ORIGINAL TIMING SERIES has 180 method-instance records and nine group
summaries. LP-Feasible completed 36 runs and timed out on 24. LP-Newton
completed 56, timed out on two, and had two numerical failures. Direct HiGHS
completed all 60. Detailed histories of the first 20 original instances were
lost during an external execution interruption. Their saved result rows and
feasibility maxima remain available. This loss is documented explicitly;
diagnostic traces are not presented as recovered original histories.

The SEPARATE DIAGNOSTIC SERIES has 60 records for each prototype. The guarded
LP-Feasible driver completed 35 and timed out on 25; all 60 retained terminal
points pass the stated primal-feasibility checks. A timeout point is an
incumbent, not a claim of optimality. LP-Newton completed 56, had three
algorithmic or numerical stops, and timed out once. All 60 Newton points
satisfy box bounds; 57 satisfy the scaled equality tolerance. Failed Newton
points are the last completed projections and can be infeasible for Ax=b.
The failure labels remain unchanged even if a retained point passes a later
accuracy check. The diagnostic driver may follow different trajectories from
the frozen timing implementation because it adds numerical safeguards.

All 180 saved reference/hybrid/Newton vectors are included, comprising 38,700
components. The complete scalar traces contain:
  38,145 accepted restricted-master records;
  23,103 compressed-support and affine-direction checks;
   1,108 Algorithm 4 invocation records;
     195 completed Newton-projection records; and
     184 Newton target/residual records.
Thus 62,735 trace rows are retained, without sampling or truncation. A call
to Algorithm 4 is distinct from the number of dual columns it adds.

Support data consist of cardinalities and numerical checks. Vertex identities,
convex weights, intermediate full primal vectors, full affine directions, and
Newton minor-cycle support memberships were not logged. The four unsuccessful
Newton runs retain 11 completed-projection records but no target/residual
histories. Missing quantities have not been invented.

Both series used a practical 60-second wall cutoff, including initialization.
It is an experimental choice, not a theoretical complexity bound. Diagnostic
jobs could run concurrently; their elapsed times must not replace the original
timing measurements. All failures are retained. These results do not establish
a speed advantage over production LP solvers or polynomial complexity.

Independent stress finding
--------------------------
The raw near-dependent four-variable test returned approximately 2.4 in both
the guarded method and its shared HiGHS reference. An exact rational audit of
the actual binary64 input gives optimum 2.299999991118216, making the raw
objective error about 3.03 percent despite a small equality residual. This is
a recorded accuracy failure. A separate preconditioned formulation recovers
2.299999991118216. It does not replace the failed raw observation. The full
input, exact proof, returned points and both outcomes are retained in
experiments/stress_independent_validation.json and its explanatory text.

Finding the data
----------------
experiments/results_full.json/.csv: original timing attempts, including failures.
experiments/summary.json/.csv: original timing group summaries.
experiments/histories_full.json: the available original histories only.
experiments/supplementary_hybrid.json: all hybrid/reference vectors and traces.
experiments/supplementary_hybrid.csv: compact diagnostic instance summaries.
experiments/supplementary_hybrid/: individual full records linked from that CSV.
experiments/supplementary_newton.json/.csv: returned/projection vectors,
  projection support sizes, counters, target histories, and stop reasons.
experiments/supplementary_hybrid_m100_shard/: ten retained parallel-shard records.
experiments/*metadata.json: definitions, thresholds, source hashes and provenance.
experiments/*validation*.json: numerical verification outcomes.
experiments/README.txt and Supplementary_diagnostics_README.txt: protocol details.

The split and shard files intentionally duplicate selected combined records:
they preserve the saved-record links, resume behavior and execution provenance.
The source code is frozen because its hashes are part of the scientific record.
The unchanged original READMEs also mention optional execution logs, local
development outputs, and generated LaTeX tables that are intentionally omitted
from this public-data selection. Their omission does not remove scientific
result records or code/input hashes. One optional diagnostic console log
contained a local filesystem path; it is not included. Numerical failures
and their recorded messages remain in the scientific result files.

Verification without running experiments
---------------------------------------
From this directory, run:
  python3 verify_manifest.py
This uses only the Python standard library. It checks every packaged file,
all 169 original scientific-source hashes, all 60 input hashes, series counts,
full vector/trace counts, signed zeros, and selected provenance identities.
FILE_MANIFEST.sha256 covers all package files except itself;
SCIENTIFIC_SOURCE_MANIFEST.sha256 records the original scientific-source hashes.

For the original scientific numerical validators, use a separate working copy
so that any rewritten validation reports do not change the frozen snapshot:
  python3 -m venv .venv
  .venv/bin/python -m pip install -r experiments/requirements.txt
  cd experiments
  ../.venv/bin/python validate_results.py
  ../.venv/bin/python validate_supplementary.py
These checks use NumPy and SciPy. They may rewrite generated reports; they do
not execute the full benchmark. CPU, RAM, OS, versions, thread policy and
timing provenance are recorded in environment.json and hardware.json.

Reproduction
------------
Use a separate copy for new experiments and retain the original data unchanged.
The commands in experiments/README.txt run the original benchmark; commands in
Supplementary_diagnostics_README.txt run the separate diagnostics. Some drivers
skip existing completed records on resumption. A fresh run therefore needs a
new output copy with the appropriate generated result records removed or moved
aside; keep the input files, metadata requirements and frozen source together.
Do not interpret running a resume command against this completed snapshot as a
new experiment. Full runs can take substantial time, and timing values will
depend on the execution environment. Revalidate all newly generated outputs.

Citation and publication metadata
---------------------------------
CITATION.cff identifies the authors and associated paper title. A repository
URL, release tag, DOI, release date, and reuse license have not been assigned
by this local upload package. No reviewer reports, editorial correspondence,
manuscript PDF, or response letter are included.
