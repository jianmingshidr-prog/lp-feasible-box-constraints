# Experiments of Section 4.1 and Online Resource 1, Sections S6.8–S6.11 and S8

| Folder | Content | Online Resource 1 |
|---|---|---|
| `matched/` | 300 runs on 60 LPs with dual reuse (Table 1 of the paper): `all_run_summary.csv`, `paired_comparison.csv`, `group_summary.csv`, `step_counts.csv`, `R2_instance_index.csv` (index into the archive), and `LPFeasible_dual_reuse_comparison.zip` with every run's terminal vector, status, support and trace | S6.8, Table S5, Fig. S3 |
| `conditioning/` | repeated conditioning tests on two computers | S6.9, Table S6 |
| `pilots/` | quota allocation experiments, first affine candidate, specialized selection control | S6.10, S8, Figs. S4–S5 |
| `conditioning_certified/` | dual reuse after exact equality reduction, with rational certificates | S6.11, Table S7 |
| `code/` | the code used in each of these experiments | |
| `check_profit_margins.py` | exact profit-perturbation bound of S8 | S8 |

Files are kept with their original bytes; the original identifiers in folder and archive names are preserved for traceability. `data/runs_60lp.csv` is the 300 runs of `matched/` in the common schema. See `data/INDEX.md` for the full map.
