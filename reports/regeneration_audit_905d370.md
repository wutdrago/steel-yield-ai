# Results regenerated after the audit of `905d370` (2026-12-15)

Code: commit `905d370` plus the uncommitted fixes for `reports/code_audit_905d370.md`. All runs used WSL Ubuntu-24.04 `/root/steel-yield-ai/.venv` (torch 2.15.0+cu132, RTX 5070, xgboost 3.4.1). The script SHA-256 values below equal the working-tree files these results were reviewed with. Historical outputs from before the reruns are kept in WSL at `/root/steel-yield-ai_hist_905d370/`. Full run logs are in WSL `models/rerun_audit905/`. Earlier values are also in git at `905d370`.

| Run (date, PST) | Command | Script SHA-256 (first 12) | Regenerated tracked files |
|---|---|---|---|
| 2026-12-15 18:04 | `.venv/bin/python -I src/06_v2_tabular_benchmark.py` | 06 `788d28c1f864`, 03 `52588ceb448d` | `reports/v2_tabular_benchmark.md` |
| 2026-12-15 18:05 | `.venv/bin/python -I src/11_multilab_attention_mil.py all` | 11 `1f0f21ed20e9`, 10 `94a527761ce2`, 07 `dd1f895a9dc5` | `reports/v2_multilab_attention_mil.md` (provenance line inside) |
| 2026-12-15 18:12 / 18:14 / 18:22 | `.venv/bin/python -B src/04_train_fusion.py --stage b1 --photometric {stretch,histmatch,reordered}` | 04 `a9e56df6b2d9` | WSL `models/fusion/b1_*` (untracked) |
| 2026-12-15 18:33 | `.venv/bin/python -I src/05_make_report.py` (in WSL, not Windows) | 05 `31587eed41d5` | `reports/master_comparison.{csv,md}`, `reports/figures/master_comparison.png` |

## 06: label change only

Every metric CSV (`ablation_metrics`, `ablation_paired_tests`, `conformal`, `netl_joint_summary`) is byte-identical to the historical run. The report differs only in the two renamed SteelBench checks and the caveat text.

## 11: MIL standardisers fitted on inner-training heats only

Per-heat macro MAE, MPa. `base` and `mean` do not use the MIL and are unchanged; the 10-reproduction check still passes.

| Result | 905d370 | Rerun |
|---|---|---|
| A low_mag_all_22: attn vs mean (Wilcoxon p) | 63.67 vs 64.37 (0.166) | 64.04 vs 64.37 (0.443) |
| A low_mag_clean_19: attn vs mean (p) | 33.01 vs 33.26 (0.541) | 33.36 vs 33.26 (0.922) |
| A Holm-significant | 0 / 2 | 0 / 2 |
| A MIL direct, all_22 / clean_19 | 103.4 / 78.3 | 104.7 / 79.4 |
| B LOHO attn: all / NETL / EPFL | 87.16 / 58.17 / 246.63 | 97.94 / 58.01 / 317.59 |
| B LOHO NETL attn vs base, p (uncorrected) | 0.030 | 0.014 |
| B LOLO attn: train NETL -> EPFL / train EPFL -> NETL | 226.3 / 206.2 | 220.2 / 203.5 |
| Lab probe (balanced accuracy) | 1.00 | 1.00 |

## 04 B1: training-fold-only histogram reference, content-keyed cache

`stretch` uses no reference and reproduces the historical run exactly. That confirms the cache and fold rewrite. Per fold, the training-only reference is one of `CPJ15/11`, `CPJ15/14`, `P92/10`, `P92HBN/23` (all22) or `CPJ15/1`, `CPJ15/9`, `P92/3` (clean19). The old cohort-wide reference `P92/10` is selected in 1 of 22 folds.

| Mode, view: tab_micronet MAE (Wilcoxon p; shuffle perm p) | 905d370 | Rerun |
|---|---|---|
| histmatch all22 | 70.40 (0.463; 0.333) | 70.96 (0.726; 0.429) |
| histmatch clean19 | 33.42 (0.080; 0.905) | 31.47 (0.860; 0.143) |
| reordered all22 | 68.35 (0.017; 0.095) | 68.30 (0.050; 0.048) |
| reordered clean19 | 31.99 (0.679; 0.476) | 31.64 (0.541; 0.238) |
| No-chemistry temp_micronet all22, histmatch / reordered | 94.70 / 101.83 | 88.79 / 97.39 |
| Max \|rho\| vs raw std, image / heat: histmatch | 0.891 / 0.914 | 0.896 / 0.927 |
| Max \|rho\| vs raw std, image / heat: reordered | 0.282 / 0.479 | 0.281 / 0.467 |
| B1 verdict (all modes) | FAIL | FAIL |

## Prose updated to the rerun

`README.md` (B1 table, no-chemistry paragraph, pitfall 5), the app's "Audit & benchmark" tab, `CLAUDE.md` and the v1 `reordered` leak reference in `src/10_physical_scale_vision.py` / `reports/v2_physical_scale_vision.md` (0.28 / 0.48 -> 0.28 / 0.47; a quoted constant, 10 itself was not rerun) now quote the rerun values. The 905d370 values remain only in this file and in git history.
