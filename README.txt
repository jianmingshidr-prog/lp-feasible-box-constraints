NUMERICAL DATA AND CODE -- RELEASE v2.1.3

Numerical data and code for
"An LP-Feasible Method with Finite Termination for Linear Programming
with Box Constraints"
Yuki Matsuno and Jianming Shi

Release v2.1.3 is the single integrated data set for the paper and its
Online Resource 1. START WITH data/INDEX.md: it maps every table and figure
to its data files, code, instance generators and seeds.

  data/       integrated run tables of the experiments of Sections 4.1-4.3 in one
              common CSV schema (runs_60lp.csv, runs_250lp.csv,
              runs_structured.csv), the instance list (instances.csv), the
              scripts that build them from the original records
              (build_data.py) and that recompute the published numbers
              (verify_data.py), and SHA256SUMS
  studies/    the experiment of Section 4.1 (Table 1) with all run records, and
              the experiments of Online Resource 1, Sections S6.8-S6.11 and S8
  r2_block_lpf/  the experiments of Sections 4.2-4.3 (Table 2, Figs. 2-3)
  experiments/, research_v3/  the experiments of Online Resource 1, S6.1-S6.7

The release asset lpf-box-data-v2.1.3.zip contains the whole tree together
with the 250-LP instance files in r2_block_lpf/exp/instances/ and
r2_block_lpf/exp_supp/instances/, where the scripts read them. No numerical result
differs from v2.1.1; v2.1.3 changes only the wording of the documentation. The test family called "Positive" in the paper is stored
under the name r1draft (r2_block_lpf/exp_supp/, exp_supp_v2/).

Release v2.1.0 updated the folder r2_block_lpf/ (5025 files) with the
final results of the structured-problem experiment (Section 4.3): Block LP-Feasible runs with the
fixed Phase I (structured/studyB_blf_v3fix.jsonl), the run-start log
(structured/progress.log), the three runs that overlapped a load spike and were
repeated on an idle machine (structured/flagged_records.json, m2_rerun.jsonl;
the replaced records are kept in studyB_m2.jsonl.orig), and the exact script
that generates Table S11 of Online Resource 1 and the data of Fig. 3 of the paper
(r2_block_lpf/tables_final/). Start with r2_block_lpf/README.md.

The instances of the 250-LP experiment (Section 4.2) are unchanged; they are also in the asset
r2_instances_v2.0.0.zip of release v2.0.0 (unzip inside r2_block_lpf/).
The structured instances are regenerated from their seeds.

All files of v1.2.0 are kept unchanged at their paths. The previous root
README, citation, release metadata and file manifest are retained under
release_history/. No manuscript or correspondence is included. No license
terms are added or changed.

r2_block_lpf/matlab_fixed/ holds a corrected copy of an earlier MATLAB prototype
(v1.x) and its cross-check on 16 instances; the timings of that prototype
should not be used.

FILE_MANIFEST.sha256 lists the SHA-256 of every file; verify_manifest.py and
verify_substantive_release.py check the v1.x content as before.
