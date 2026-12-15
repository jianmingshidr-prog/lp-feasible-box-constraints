NUMERICAL DATA AND CODE -- RELEASE v2.1.1

Block LP-Feasible: code and data for the second revision (R2) of
"An LP-Feasible Method with Finite Termination for Linear Programming
with Box Constraints"
Yuki Matsuno and Jianming Shi

Release v2.1.1 changes only r2_block_lpf/README.md and the root metadata, so that table
and figure numbers match the final submitted revision (Fig. 3; Supplement Tables S8-S11).
All code and data are identical to v2.1.0.

Release v2.1.0 updated the folder r2_block_lpf/ (5025 files) with the
final results of the structured-problem study: Block LP-Feasible runs with the
fixed Phase I (structured/studyB_blf_v3fix.jsonl), the run-start log
(structured/progress.log), the three runs that overlapped a load spike and were
repeated on an idle machine (structured/flagged_records.json, m2_rerun.jsonl;
the replaced records are kept in studyB_m2.jsonl.orig), and the exact script
that generates Supplement Table S11 and the data of Fig. 3 of the paper
(r2_block_lpf/tables_final/). Start with r2_block_lpf/README.md.

The instances of the 250-LP study are unchanged; they are in the asset
r2_instances_v2.0.0.zip of release v2.0.0 (unzip inside r2_block_lpf/).
The structured instances are regenerated from their seeds.

All files of v1.2.0 are kept unchanged at their paths. The previous root
README, citation, release metadata and file manifest are retained under
release_history/v2.1.0/, release_history/v2.0.0/ and release_history/v1.2.0/. No manuscript, reviewer
report, response letter, or private research draft is included. No license
terms are added or changed.

The timing table of the first revision is withdrawn: the corrected MATLAB code
and the cross-check are in r2_block_lpf/matlab_fixed/.

FILE_MANIFEST.sha256 lists the SHA-256 of every file; verify_manifest.py and
verify_substantive_release.py check the v1.x content as before.
