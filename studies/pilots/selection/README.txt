Specialized selection on the eight quota LPs
14 December 2026

The formula version of LP-Feasible and two versions of a groupwise
selector solved each of the eight existing HiGHS pilot LPs three times.
Each method occupied each order position once per LP. The 72 observations
are a separate experiment using the same eight inputs. All vectors matched
an independent full sort exactly. The verification also checks all 21
returned box-vertex dual certificates by exact rational arithmetic.

CPU milliseconds, median of three trials per input

Input               LP-Feasible     Groups supplied     Matrix supplied
equal_272001              0.276               0.067               0.198
equal_272002              0.169               0.091               0.196
equal_272003              0.215               0.067               0.231
unequal_272001            0.320               0.103               0.407
unequal_272002            0.711               0.104               0.610
unequal_272003            0.361               0.108               0.455
swap_272001             705.772               0.107               0.245
shuffle_272002          260.683               0.080               0.296

The selector with group membership and quotas supplied was faster on all
eight LPs. With recognition and extraction from the dense matrix included,
the selector was faster on four LPs, including both controls. The formula
was faster on the other four. Wall times gave the same counts. These are
short timings on one machine. Differences of a few hundredths of a
millisecond should be interpreted cautiously.

Method and inputs

Each column belongs to one group and has unit coefficient. Each variable
lies in [0,1] and each group must sum to an integer quota k. In any group,
transferring mass from a lower-profit item to a higher-profit one improves
the objective while respecting the quota. It suffices to set the k largest
profit entries to one and all others to zero. The selector uses NumPy
argpartition, which handles ties by choosing any k among tied candidates
at the threshold as needed. Zero and full quotas have separate branches.
All eight measured inputs have distinct profits.

The groups version receives the lists of member indices, quota integers
and costs, as a domain-specific solver might. The matrix version receives
the original dense LP arrays and times the checks for unit bounds, unit
partition structure, integer quotas and feasibility of those quotas,
along with the recovery of member indices. The formula method receives
the original LP arrays and calls the unchanged HiGHS pilot's formula
implementation, including the midpoint and vertex checks and any fallback.
Every measurement includes constructing the full vector and computing
its objective. All input arrays are in memory. Warm-up, external validation
and serialization are outside the timer. The driver runs serially with
one solver and BLAS thread. The plan and hashes were recorded before
measurement. Exact trial order, versions and settings appear in protocol.json.

Reproduction

Place the extracted Revision_27_HiGHS_Pilot directory and this
Revision_27_Selection_Control directory side by side. Both directories
must retain their names. Use Python 3.12 with NumPy 2.3.5 and SciPy 1.18.1.
The earlier pilot supplies the eight inputs, protocol and source modules.

To check the saved results without solving, run in this folder

    python3 -B verify.py

The check regenerates per_input.csv, trials.csv and validation.json from
observations.json. The first CSV has medians and ratios. A formula-over-
selector ratio above one means selection was faster. The second CSV gives
individual observations and objective checks. The JSON preserves hashes.

For fresh observations copy benchmark_selection.py and verify.py into a
new directory beside the extracted HiGHS pilot and run there

    python3 -B benchmark_selection.py
    python3 -B verify.py

The driver refuses to replace measured observations. Fresh measurements
will vary. This README describes the original run.
