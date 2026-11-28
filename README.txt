NUMERICAL DATA AND CODE — RELEASE v1.1.0

An LP-Feasible Method with Finite Termination for Linear Programming
with Box Constraints
Yuki Matsuno and Jianming Shi

This cumulative release preserves all 169 scientific files from v1.0.0
byte for byte and adds two separately identified, newly observed studies.
No manuscript, reviewer report, response letter, or private author note is
included. Historical results are not replaced by the new observations.

NEW MATCHED COMPARISON (experiments/matched_v2/)
225 prespecified serial, single-thread attempts: 180 primary attempts on the
60 saved inputs, 36 extra repeatability attempts on six preselected cases,
and nine 180-second sensitivity attempts on three preselected cases. The
primary and repeated budgets are 60 wall-clock seconds. The final guarded
hybrid and pure-dual ablation use identical initialization, restricted
masters, tolerances, and dual safeguards; only geometric pricing is disabled
for the ablation. LP-Newton retains its own unchanged algorithm.

Primary completion counts:
  guarded_hybrid: {'completed': 35, 'time_limit': 25}
  pure_dual: {'completed': 35, 'time_limit': 25}
  lp_newton: {'completed': 56, 'numerical_failure': 2, 'time_limit': 2}

The protocol, source hashes, execution order, environment/session metadata,
all 225 individual records, final vectors, recorded supports and traces,
summary CSV/JSON files, and record-validation tools are included. Failed
attempts and interrupted incumbents remain explicit. CPU ratios compare
common successes only. Repeated ranges and the three-case longer-budget
study have the limited scope stated in the study README.

INDEPENDENT CONDITIONING (experiments/conditioning_v2/)
45 controlled inputs and 135 diagnostic attempts: dimensions n=4,16,40,
canonical controls, near dependence, reciprocal row scaling, and exact
redundancy. Each actual binary64 input has an exact rational primal/dual
optimality certificate and verified forward/recovery row transforms.
Post-run checks use exact rational dot products and canonical residuals.
The raw representations receive no additional row preprocessing or known recovery
transformation. Solver-internal processing remains unchanged.
The 10-second diagnostic budget is not used for comparative timing claims.

Independent successful completions:
  guarded_hybrid: 22/45; normal returns failing independent checks: 18
  pure_dual: 22/45; normal returns failing independent checks: 17
  lp_newton: 10/45; normal returns failing independent checks: 27

VERIFY AND REPRODUCE
Run python3 verify_manifest.py from this directory to verify file hashes.
The two new study READMEs specify algorithms, timing boundaries, limitations,
field meanings, and commands. Existing experiments/requirements.txt lists
the numerical dependencies. Validation reads saved data and does not rerun
solvers. The canonical raw observations are the individual JSON records in
matched_v2/runs/ and conditioning_v2/records/. Redundant aggregate results.json
files are omitted; their study scripts regenerate them from those records.

Rerunning a study skips existing completed records. For a fresh reproduction,
use a separate working copy with the published run records moved aside;
keep this release archive unchanged. Timings are machine-dependent. Solver
failures remain failures even if a later check accepts a retained point.

In the new studies' text logs, the local revision-directory path prefix is
replaced by <REVISION_ROOT> for portability. Warning messages are retained;
input arrays, numerical observations, certificates and program sources are
unchanged. The earlier 169-file snapshot is preserved byte for byte.

MANIFESTS
SCIENTIFIC_SOURCE_MANIFEST.sha256: the unchanged 169-file v1.0.0 snapshot.
EXTENSION_SOURCE_MANIFEST.sha256: new study files.
FILE_MANIFEST.sha256: every file in this cumulative release except itself.
No license terms have been added or changed by this update.
