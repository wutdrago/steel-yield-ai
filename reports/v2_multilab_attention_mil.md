# v2 Phase 1.5: Gated Attention MIL over physical-scale DINOv2 (NETL + EPFL)

_Provenance: `python src/11_multilab_attention_mil.py all`; script sha256[:12]: 11 1f0f21ed20e9, 10 94a527761ce2, 07 dd1f895a9dc5, 06 788d28c1f864, 03 52588ceb448d; rerun for audit 905d370 fixes: base 905d370 + uncommitted worktree diff (vigorous-clarke-e98dc3), 2026-12-15T18:05:45-08:00._

Frozen `facebook/dinov2-small` patch CLS embeddings at 0.5 um/px (src/10 patcher + cache). Gated attention MIL (Ilse et al. 2018) fitted per training fold (AdamW wd 0.01, dropout 0.25, patch dropout 0.25, early stopping on an inner split of training heats, 3 seed(s) averaged). Attention-pooled and mean-pooled vectors go through the SAME in-fold 8-PC PCA + XGBoost. microns_per_px and lab are never features.

## EPFL electron images (SE channel of the .h5oina maps)

Patches per target scale under `compute_physical_grid` (max upscale 1.5x; 0 with s > 1.5 = refused, never upscaled).

```
          specimen_id  height_px  width_px  x_step_um  y_step_um  tilt_deg             detector  saturated_frac  s@0.5  patches@0.5  s@0.25  patches@0.25  s@0.1  patches@0.1
   EPFL-316L-Al1.5_AB        704      1024      0.278      0.278    20.000  SE/Electron Image 4           0.000  0.556            2   1.112            15  2.780            0
 EPFL-316L-Al1.5_A800        704      1024      0.199      0.199    20.000  SE/Electron Image 2           0.000  0.397            1   0.794             6  1.985            0
EPFL-316L-Al1.5_A1200        704      1024      0.199      0.199    20.000  SE/Electron Image 3           0.000  0.397            1   0.794             6  1.985            0
 EPFL-316L-Al1.8_A600        704      1024      0.397      0.397     0.000 SE/Electron Image 27           0.000  0.794            6   1.587             0  3.968            0
 EPFL-316L-Al1.8_A800        704      1024      0.185      0.185     0.000  SE/Electron Image 5           0.016  0.370            1   0.741             6  1.852            0
EPFL-316L-Al1.8_A1200       1408      2048      0.174      0.174     0.000  SE/Electron Image 8           0.000  0.347            6   0.695            24  1.737            0
   EPFL-316L-Al1.2_AB       1408      2048      0.347      0.347    70.000  SE/Electron Image 1           0.000  0.694           24   1.388            96  3.470            0
         EPFL-316L_AB       1408      2048      0.139      0.139    70.000  SE/Electron Image 1           0.006  0.278            2   0.556            15  1.390           96
```

## Benchmark A: NETL low-mag, attention MIL vs mean pool (LOHO)

Per-heat macro MAE (MPa). Primary: attn vs mean on both settings (Holm over 2). `p_vs_shuffled`: bag embeddings permuted among heats and the MIL refitted (5 seeds, floor 0.167). `mil_direct` = the MIL head's own prediction (descriptive).

```
         setting  heats  rows  attn_macro  mean_macro  d(attn-mean)  heats_better  heats_worse  wilcoxon_p  base_macro  p(attn vs base)  mil_direct_macro  reproduces_10  median_best_epoch  ctrl_d(attn_shuffled-mean)  p_vs_shuffled  holm_p(2 primary)
  low_mag_all_22     22   221      64.037      64.369        -0.332            13            9       0.443      70.907            0.059           104.683           True            161.500                       5.244          0.167              0.887
low_mag_clean_19     19   185      33.364      33.264         0.099            10            9       0.922      35.363            0.258            79.395           True            133.000                       3.647          0.167              0.922
```

## Benchmark B: NETL low-mag + EPFL (LOHO over both labs; leave-one-lab-out diagnostic)

EPFL yield strengths are computed from raw curves (+-10 %, see CLAUDE.md); EPFL heats = 4 alloys with 8 specimen bags. Base = 17 elements + T (no heat-treatment column: within an EPFL alloy only the image differs between conditions). Elements EPFL does not report stay NaN, so missingness can act as a lab flag (as B/N/O did for HR in v1).

```
          split scope  heats  rows  base_macro  mean_macro  attn_macro  mil_direct_macro  p(attn vs mean)  p(attn vs base)
           LOHO   all     26   232      91.993      88.127      97.944           110.599            0.940            0.367
           LOHO  NETL     22   221      68.607      59.786      58.009            85.886            0.305            0.014
           LOHO  EPFL      4    11     220.612     243.999     317.589           246.521              NaN              NaN
LOLO train NETL  EPFL      4    11     230.881     224.574     220.227           203.815              NaN              NaN
LOLO train EPFL  NETL     22   221     440.850     209.453     203.543           187.548              NaN              NaN
```

## Confound diagnostics (never features)

```
                             diagnostic  scope  n_bags     stat  max_abs_rho    pc  p_uncorrected
                           contrast_rho   NETL      22 raw_mean        0.398 3.000          0.067
                           contrast_rho   NETL      22  raw_std        0.426 1.000          0.048
                           contrast_rho   EPFL       8 raw_mean        0.643 1.000          0.086
                           contrast_rho   EPFL       8  raw_std        0.595 1.000          0.120
                           contrast_rho pooled      30 raw_mean        0.335 6.000          0.070
                           contrast_rho pooled      30  raw_std        0.440 3.000          0.015
lab_probe_bal_acc (LOHO, mean-pool PCs) pooled      30      NaN        1.000   NaN            NaN
```

## Attention summaries (held-out bags, Benchmark B LOHO)

`eff_patches` = 1 / sum(a^2) (= n_patches for uniform attention); `norm_entropy` 1 = uniform.

```
                  bag  lab  n_patches  max_weight  eff_patches  norm_entropy
                CPJ-1 NETL         88       0.013       87.709         1.000
               CPJ-10 NETL         96       0.012       95.567         1.000
               CPJ-11 NETL         96       0.012       95.630         1.000
               CPJ-12 NETL         96       0.012       95.513         0.999
               CPJ-13 NETL         96       0.012       95.425         0.999
               CPJ-14 NETL         96       0.012       95.527         0.999
               CPJ-15 NETL         96       0.012       95.672         1.000
               CPJ-16 NETL         96       0.012       95.696         1.000
               CPJ-17 NETL         96       0.011       95.854         1.000
                CPJ-2 NETL         96       0.012       95.698         1.000
                CPJ-3 NETL         96       0.012       95.717         1.000
                CPJ-4 NETL         96       0.014       94.870         0.999
                CPJ-5 NETL         96       0.013       95.333         0.999
                CPJ-6 NETL         96       0.013       94.553         0.998
                CPJ-7 NETL         96       0.012       95.734         1.000
               CPJ-7J NETL         96       0.012       95.708         1.000
               CPJ-8A NETL         96       0.012       95.537         0.999
                CPJ-9 NETL         96       0.012       95.642         1.000
         EPFL-316L_AB EPFL          2       0.505        2.000         1.000
   EPFL-316L-Al1.2_AB EPFL         24       0.045       23.942         1.000
EPFL-316L-Al1.5_A1200 EPFL          1       1.000        1.000         1.000
 EPFL-316L-Al1.5_A800 EPFL          1       1.000        1.000         1.000
   EPFL-316L-Al1.5_AB EPFL          2       0.502        2.000         1.000
EPFL-316L-Al1.8_A1200 EPFL          6       0.176        5.990         1.000
 EPFL-316L-Al1.8_A600 EPFL          6       0.175        5.988         0.999
 EPFL-316L-Al1.8_A800 EPFL          1       1.000        1.000         1.000
               P92HBN NETL         96       0.012       95.779         1.000
               P92LBN NETL         96       0.012       95.797         1.000
               P92STD NETL         96       0.013       95.661         1.000
                  TAF NETL         96       0.012       95.752         1.000
```

Top-3 patches per bag:

- CPJ-1: 15.png@(4,37) 0.013; 22.png@(2,35) 0.013; 16.png@(226,35) 0.013
- CPJ-10: 1.png@(226,259) 0.012; 5.png@(2,259) 0.012; 3.png@(2,259) 0.012
- CPJ-11: 26.png@(2,35) 0.012; 21.png@(226,35) 0.012; 3.png@(2,259) 0.012
- CPJ-12: 21.png@(227,36) 0.012; 15.png@(2,259) 0.012; 5.png@(2,259) 0.012
- CPJ-13: 14.png@(2,35) 0.012; 21.png@(2,35) 0.012; 16.png@(226,35) 0.012
- CPJ-14: 23.png@(226,258) 0.012; 12.png@(227,260) 0.012; 6.png@(2,35) 0.012
- CPJ-15: 13.png@(226,259) 0.012; 17.png@(2,259) 0.012; 8.png@(2,35) 0.012
- CPJ-16: 5.png@(226,35) 0.012; 21.png@(226,35) 0.012; 12.png@(2,259) 0.011
- CPJ-17: 14.png@(3,36) 0.011; 17.png@(227,36) 0.011; 4.png@(226,259) 0.011
- CPJ-2: 6.png@(2,259) 0.012; 5.png@(2,35) 0.012; 9.png@(3,36) 0.012
- CPJ-3: 21.png@(226,35) 0.012; 22.png@(2,35) 0.012; 23.png@(3,260) 0.011
- CPJ-4: 12.png@(2,35) 0.014; 6.png@(226,35) 0.013; 5.png@(2,259) 0.013
- CPJ-5: 12.png@(226,259) 0.013; 19.png@(227,260) 0.012; 23.png@(227,260) 0.012
- CPJ-6: 18.png@(2,35) 0.013; 12.png@(227,260) 0.013; 1.png@(2,259) 0.013
- CPJ-7: 14.png@(227,36) 0.012; 133.png@(226,259) 0.011; 11.png@(2,259) 0.011
- CPJ-7J: 8.png@(226,259) 0.012; 18.png@(226,35) 0.012; 11.png@(2,259) 0.011
- CPJ-8A: 6.png@(2,259) 0.012; 4.png@(2,35) 0.012; 9.png@(2,259) 0.012
- CPJ-9: 15.png@(2,259) 0.012; 19.png@(226,259) 0.012; 19.png@(226,35) 0.012
- EPFL-316L_AB: epfl:EPFL-316L_AB@(83,60) 0.505; epfl:EPFL-316L_AB@(83,284) 0.495
- EPFL-316L-Al1.2_AB: epfl:EPFL-316L-Al1.2_AB@(712,486) 0.045; epfl:EPFL-316L-Al1.2_AB@(488,710) 0.045; epfl:EPFL-316L-Al1.2_AB@(264,262) 0.045
- EPFL-316L-Al1.5_A1200: epfl:EPFL-316L-Al1.5_A1200@(28,91) 1.000
- EPFL-316L-Al1.5_A800: epfl:EPFL-316L-Al1.5_A800@(28,91) 1.000
- EPFL-316L-Al1.5_AB: epfl:EPFL-316L-Al1.5_AB@(83,60) 0.502; epfl:EPFL-316L-Al1.5_AB@(83,284) 0.498
- EPFL-316L-Al1.8_A1200: epfl:EPFL-316L-Al1.8_A1200@(20,244) 0.176; epfl:EPFL-316L-Al1.8_A1200@(244,468) 0.174; epfl:EPFL-316L-Al1.8_A1200@(20,20) 0.169
- EPFL-316L-Al1.8_A600: epfl:EPFL-316L-Al1.8_A600@(279,294) 0.175; epfl:EPFL-316L-Al1.8_A600@(279,518) 0.173; epfl:EPFL-316L-Al1.8_A600@(279,70) 0.171
- EPFL-316L-Al1.8_A800: epfl:EPFL-316L-Al1.8_A800@(18,77) 1.000
- P92HBN: 23.png@(226,259) 0.012; 6.png@(2,259) 0.012; 16.png@(226,259) 0.012
- P92LBN: 22.png@(227,36) 0.012; 18.png@(227,36) 0.011; 21.png@(226,35) 0.011
- P92STD: 5.png@(226,259) 0.013; 14.png@(2,35) 0.012; 6.png@(226,35) 0.012
- TAF: 6.png@(226,35) 0.012; 22.png@(226,259) 0.012; 18.png@(2,35) 0.012
