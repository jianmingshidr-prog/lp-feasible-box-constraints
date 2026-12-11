NUMERICAL DATA AND CODE -- RELEASE v2.0.0

Block LP-Feasible: code and data for the second revision (R2) of
"An LP-Feasible Method with Finite Termination for Linear Programming
with Box Constraints"
Yuki Matsuno and Jianming Shi

This cumulative release adds the folder r2_block_lpf/ (5008 files): the final
Block LP-Feasible implementation, the benchmark drivers, the frozen protocols,
all per-run records, solution vectors and result tables of the R2 experiments
(200 main instances in four families plus 50 R1-draft instances, compared with
LP-Newton and HiGHS), the structured-problem study (few-rows and continuous
resource-allocation families up to n = 10^6), the paired pricing test, the
corrected MATLAB code of the first revision with its 16-instance cross-check,
and the scripts that regenerate the paper's tables. Start with
r2_block_lpf/README.md. The instance files are in the release asset
r2_instances_v2.0.0.zip (unzip inside r2_block_lpf/).

All files of v1.2.0 are kept unchanged at their paths. The previous root
README, citation, release metadata and file manifest are retained under
release_history/v1.2.0/. No manuscript, reviewer report, response letter,
or private research draft is included. No license terms are added or changed.

The timing table of the first revision is withdrawn: the corrected MATLAB code
and the cross-check are in r2_block_lpf/matlab_fixed/.

The BLF timings of the structured study in this release are provisional (runs
before a Phase I scaling fix that is included in r2_block_lpf/blocklpf_v3/);
the idle-machine rerun will be added in release v2.1.0.

FILE_MANIFEST.sha256 lists the SHA-256 of every file; verify_manifest.py and
verify_substantive_release.py check the v1.x content as before.
