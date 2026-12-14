# Master comparison - leave-one-heat-out yield-strength prediction

Cohort: 100 µm low-mag micrographs (CPJ + P92 + TAF). Views: **all22** = all 22 heats; **clean19** = retrained and scored without CPJ-4/5/6 (suspect labels, kept in the main benchmark). Every model uses the same folds, XGBoost parameters and 5 seeds. *Base* = the same model without image features. *perm p* = share of 20 shuffled-embedding runs at least as good as the real embedding. *leak* = max |Spearman ρ| between embedding PCs 1-3 and raw image contrast (std).

![master comparison](figures/master_comparison.png)

## with_chemistry

| approach | view | MAE_MPa | RMSE_MPa | R2 | heats_better_than_base | wilcoxon_p_vs_base | shuffle_sd_MAE | perm_p_vs_shuffles | contrast_leak_max_abs_rho | source |
|---|---|---|---|---|---|---|---|---|---|---|
| Tabular XGBoost (composition + temperature) | all22 | 70.8 | 118.5 | 0.691 |  |  |  |  |  | 03 |
| + classical grain features (8 heat medians) | all22 | 62.6 | 110.2 | 0.732 | 14/22 | 0.105 |  |  |  | 03 |
| + MicroNet B1 [percentile stretch] | all22 | 69.4 | 119.2 | 0.687 | 15/22 | 0.176 |  | 0.190 | 0.64 | 04 b1 stretch |
| control: raw brightness + contrast only | all22 | 71.3 | 120.6 | 0.679 | 12/22 | 0.975 |  |  |  | 04 b1 stretch |
| control: shuffled MicroNet [percentile stretch] | all22 | 71.5 | 118.7 | 0.690 |  |  | 1.84 |  |  | 04 b1 stretch |
| + MicroNet B1 [fixed denoise + hist. match] | all22 | 70.4 | 117.6 | 0.695 | 15/22 | 0.463 |  | 0.333 | 0.91 | 04 b1 histmatch |
| control: shuffled MicroNet [fixed denoise + hist. match] | all22 | 70.9 | 118.4 | 0.691 |  |  | 1.53 |  |  | 04 b1 histmatch |
| + MicroNet B1 [stretch + noise-scaled denoise + hist. match] | all22 | 68.4 | 114.8 | 0.710 | 15/22 | 0.017 |  | 0.095 | 0.48 | 04 b1 reordered |
| control: shuffled MicroNet [stretch + noise-scaled denoise + hist. match] | all22 | 71.0 | 118.3 | 0.691 |  |  | 1.33 |  |  | 04 b1 reordered |
| Tabular XGBoost (composition + temperature) | clean19 | 31.6 | 50.9 | 0.917 |  |  |  |  |  | 03 |
| + classical grain features (8 heat medians) | clean19 | 31.7 | 51.3 | 0.916 | 11/19 | 0.953 |  |  |  | 03 |
| + MicroNet B1 [percentile stretch] | clean19 | 31.6 | 53.1 | 0.910 | 10/19 | 0.541 |  | 0.333 | 0.64 | 04 b1 stretch |
| control: raw brightness + contrast only | clean19 | 32.6 | 55.2 | 0.902 | 9/19 | 0.651 |  |  |  | 04 b1 stretch |
| control: shuffled MicroNet [percentile stretch] | clean19 | 32.4 | 51.3 | 0.916 |  |  | 1.19 |  |  | 04 b1 stretch |
| + MicroNet B1 [fixed denoise + hist. match] | clean19 | 33.4 | 54.2 | 0.906 | 7/19 | 0.080 |  | 0.905 | 0.91 | 04 b1 histmatch |
| control: shuffled MicroNet [fixed denoise + hist. match] | clean19 | 32.3 | 51.3 | 0.916 |  |  | 0.86 |  |  | 04 b1 histmatch |
| + MicroNet B1 [stretch + noise-scaled denoise + hist. match] | clean19 | 32.0 | 51.8 | 0.914 | 12/19 | 0.679 |  | 0.476 | 0.48 | 04 b1 reordered |
| control: shuffled MicroNet [stretch + noise-scaled denoise + hist. match] | clean19 | 32.0 | 51.0 | 0.917 |  |  | 1.10 |  |  | 04 b1 reordered |

## no_chemistry (temperature only)

| approach | view | MAE_MPa | RMSE_MPa | R2 | heats_better_than_base | wilcoxon_p_vs_base | shuffle_sd_MAE | perm_p_vs_shuffles | contrast_leak_max_abs_rho | source |
|---|---|---|---|---|---|---|---|---|---|---|
| Temperature only | all22 | 95.2 | 135.1 | 0.598 |  |  |  |  |  | 04 b1 stretch |
| + MicroNet B1 [percentile stretch] | all22 | 84.2 | 141.3 | 0.560 | 16/22 | 0.113 |  | 0.048 | 0.64 | 04 b1 stretch |
| control: shuffled MicroNet [percentile stretch] | all22 | 120.3 | 157.6 | 0.447 |  |  | 13.79 |  |  | 04 b1 stretch |
| + MicroNet B1 [fixed denoise + hist. match] | all22 | 94.7 | 133.0 | 0.611 | 13/22 | 0.775 |  | 0.048 | 0.91 | 04 b1 histmatch |
| control: shuffled MicroNet [fixed denoise + hist. match] | all22 | 120.4 | 157.8 | 0.447 |  |  | 12.98 |  |  | 04 b1 histmatch |
| + MicroNet B1 [stretch + noise-scaled denoise + hist. match] | all22 | 101.8 | 135.3 | 0.596 | 11/22 | 1.000 |  | 0.143 | 0.48 | 04 b1 reordered |
| control: shuffled MicroNet [stretch + noise-scaled denoise + hist. match] | all22 | 117.8 | 154.0 | 0.473 |  |  | 11.11 |  |  | 04 b1 reordered |
| Temperature only | clean19 | 75.4 | 98.8 | 0.687 |  |  |  |  |  | 04 b1 stretch |
| + MicroNet B1 [percentile stretch] | clean19 | 69.3 | 105.6 | 0.642 | 13/19 | 0.441 |  | 0.095 | 0.64 | 04 b1 stretch |
| control: shuffled MicroNet [percentile stretch] | clean19 | 97.0 | 127.2 | 0.474 |  |  | 13.01 |  |  | 04 b1 stretch |
| + MicroNet B1 [fixed denoise + hist. match] | clean19 | 72.4 | 105.8 | 0.641 | 11/19 | 0.738 |  | 0.190 | 0.91 | 04 b1 histmatch |
| control: shuffled MicroNet [fixed denoise + hist. match] | clean19 | 92.0 | 119.4 | 0.534 |  |  | 16.19 |  |  | 04 b1 histmatch |
| + MicroNet B1 [stretch + noise-scaled denoise + hist. match] | clean19 | 75.7 | 109.4 | 0.616 | 11/19 | 0.922 |  | 0.238 | 0.48 | 04 b1 reordered |
| control: shuffled MicroNet [stretch + noise-scaled denoise + hist. match] | clean19 | 88.9 | 116.8 | 0.551 |  |  | 19.76 |  |  | 04 b1 reordered |

## all_32_heats (both cohorts)

| approach | view | MAE_MPa | RMSE_MPa | R2 | heats_better_than_base | wilcoxon_p_vs_base | shuffle_sd_MAE | perm_p_vs_shuffles | contrast_leak_max_abs_rho | source |
|---|---|---|---|---|---|---|---|---|---|---|
| Tabular XGBoost (composition + temperature) | all32 | 62.1 | 99.2 | 0.816 |  |  |  |  |  | 03 |
| + classical grain features (8 heat medians) | all32 | 59.9 | 95.9 | 0.827 | 15/32 | 0.875 |  |  |  | 03 |
| Tabular XGBoost (composition + temperature) | clean29 | 35.7 | 50.9 | 0.936 |  |  |  |  |  | 03 |
| + classical grain features (8 heat medians) | clean29 | 35.2 | 51.1 | 0.936 | 17/29 | 0.522 |  |  |  | 03 |
