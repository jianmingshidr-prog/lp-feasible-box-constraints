NUMERICAL DATA AND CODE -- RELEASE v1.2.0

Box-constrained linear programming: persistent restricted masters,
intrinsic pricing, and reference-free exact certification
Yuki Matsuno and Jianming Shi

This cumulative scientific-data release preserves all 649 scientific files
from v1.1.0 byte for byte, including the original 169 v1.0.0 files. Previous
observations are not overwritten or reclassified. The previous root README,
citation, release metadata and full manifest are retained under
release_history/v1.1.0/. No manuscript, reviewer report, response letter,
or private research draft is included. No license terms are added or changed.

NEW PERSISTENT-MASTER STUDY (experiments/persistent_v3/)

The frozen design contains 315 attempts: 60 original saved inputs evaluated
by five methods (300 primary attempts), plus the same three difficult inputs
selected in v1.1.0 evaluated by all five methods with longer limits (15
sensitivity attempts). Methods are persistent affine pricing, persistent
pure-dual pricing, persistent intrinsic residual pricing, the unchanged
LP-Newton implementation, and direct HiGHS dual simplex. Primary limits are
60 wall-clock seconds and sensitivity limits are 180 seconds. All measured
methods run serially with one solver/BLAS thread; initialization is included.
The persistent implementation caches master columns and retains a simplex
basis. The study README specifies the version-pinned private SciPy/HiGHS API,
algorithmic variants, timing boundaries, and remaining limitations.

Validated primary outcomes, copied from the preserved validation records:
  direct_highs: {"completed": 60}
  lp_newton: {"completed": 55, "numerical_failure": 1, "time_limit": 4}
  persistent_affine: {"completed": 50, "time_limit": 10}
  persistent_dual: {"completed": 50, "time_limit": 10}
  persistent_intrinsic: {"completed": 50, "time_limit": 10}

These are new implementation observations, not replacements for cold-master
v1.1.0 timings or claims that every difference is caused by basis reuse.
Failed attempts and all available terminal points remain visible. The
intrinsic selection has exact row-representation invariance; this does not
imply invariance of floating-point rank decisions or general robustness.

REFERENCE-FREE SAVED-CANDIDATE AUDIT (experiments/certification_v3/)

This study postprocesses the 135 saved H/D/N outputs on 45 row representations
of three LPs. Exact rational RREF uses only actual A,b. A fixed, objective-free
primal reconstruction and a finite list of algebraically recovered dual
multipliers produce exact original-input objective enclosures. No known
optimum, supplied canonical transformation, or additional LP optimization
enters certification. Exact certificate verification precedes separate
withheld-optimum validation. Original solver outcomes are never rewritten.

Validated postprocessing outcomes:
  guarded_hybrid: unchanged exact 9, repaired exact 31, open gap 1, repair failed 4, missing 0; positive bounded-gap certificates 0 (of 45).
  lp_newton: unchanged exact 0, repaired exact 37, open gap 3, repair failed 0, missing 5; positive bounded-gap certificates 0 (of 45).
  pure_dual: unchanged exact 10, repaired exact 29, open gap 2, repair failed 4, missing 0; positive bounded-gap certificates 0 (of 45).

Successful reconstruction can materially change a coordinate (about 0.25 in
this suite). These are newly reconstructed rational points, not rounding-only
corrections or retrospective certificates of the original vectors. Open-gap,
failed-repair and absent-candidate outcomes remain explicit. Exact rational
elimination can be expensive; no large-scale performance claim follows.

GENERIC PREPROCESSING AND FRESH SOLVES
(experiments/certification_v3/normalized_solve_v1/)

Another 135 fresh H/D/N attempts use generic exact RREF of the actual A,b,
followed by binary64 solver inputs. The conversion's exactness is recorded.
The frozen solver functions receive no known reference objective. Every
accepted postprocessed result is verified against the ORIGINAL LP arrays.
Preprocessing, solver, and certificate costs are reported separately as
diagnostics, not as a speed comparison with previous releases.

Validated fresh-pipeline outcomes:
  guarded_hybrid: unchanged exact 15, repaired exact 30, open gap 0, repair failed 0, missing 0; positive bounded-gap certificates 0 (of 45).
  lp_newton: unchanged exact 0, repaired exact 45, open gap 0, repair failed 0, missing 0; positive bounded-gap certificates 0 (of 45).
  pure_dual: unchanged exact 15, repaired exact 30, open gap 0, repair failed 0, missing 0; positive bounded-gap certificates 0 (of 45).

Both certification stages reuse a previously studied structured suite; they
are not held-out experiments. Exact validation can be representation-independent
while certificate recovery and numerical solving remain fallible.

THEORY EXAMPLE CHECKS (research_v3/)

Only the standalone exact-arithmetic example checker, its public README,
and an available validation report are supplied. The manuscript and private
theory drafts are excluded. Finite example checks support the calculations;
they do not replace mathematical proofs or establish novelty.

VERIFY AND REPRODUCE

Run python3 -B verify_substantive_release.py from the archive root. It verifies
the complete file manifest, every previous release file (using archived
metadata where appropriate), the original 169-file scientific snapshot, and
the validated counts/hashes of the three new studies. It calls no LP solver.
Study-specific READMEs give the environments, protocols, and reproduction
commands. Run reproductions in a separate working copy so the archive remains
unchanged. Local dependency environments and cache/lock/temporary/partial
files are excluded.

FILE_MANIFEST.sha256 covers every packaged file except itself.
SCIENTIFIC_SOURCE_MANIFEST.sha256 and EXTENSION_SOURCE_MANIFEST.sha256 retain
their unchanged historical meanings. SUBSTANTIVE_SOURCE_MANIFEST.sha256 lists
the added scientific files. SOURCE_PRESERVATION.json records how every one of
the 655 previously manifested files is preserved. Individual records are
canonical; summary files do not supersede them. All new observations have
passed their study-specific validators before this archive can be built.
