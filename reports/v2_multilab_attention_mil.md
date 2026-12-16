# v2 Phase 1.5: Gated Attention MIL over physical-scale DINOv2 (NETL + EPFL)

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
  low_mag_all_22     22   221      63.667      64.369        -0.701            13            9       0.166      70.907            0.054           103.415           True            145.000                       5.624          0.167              0.332
low_mag_clean_19     19   185      33.009      33.264        -0.255             6           13       0.541      35.363            0.275            78.313           True            139.000                       3.802          0.167              0.541
```

## Benchmark B: NETL low-mag + EPFL (LOHO over both labs; leave-one-lab-out diagnostic)

EPFL yield strengths are computed from raw curves (+-10 %, see CLAUDE.md); EPFL heats = 4 alloys with 8 specimen bags. Base = 17 elements + T (no heat-treatment column: within an EPFL alloy only the image differs between conditions). Elements EPFL does not report stay NaN, so missingness can act as a lab flag (as B/N/O did for HR in v1).

```
          split scope  heats  rows  base_macro  mean_macro  attn_macro  mil_direct_macro  p(attn vs mean)  p(attn vs base)
           LOHO   all     26   232      91.993      88.127      87.160           118.144            0.437            0.165
           LOHO  NETL     22   221      68.607      59.786      58.166            93.346            0.305            0.030
           LOHO  EPFL      4    11     220.612     243.999     246.626           254.538              NaN              NaN
LOLO train NETL  EPFL      4    11     230.881     224.574     226.269           199.314              NaN              NaN
LOLO train EPFL  NETL     22   221     440.850     209.453     206.185           187.865              NaN              NaN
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
                CPJ-1 NETL         88       0.013       87.751         1.000
               CPJ-10 NETL         96       0.012       95.408         0.999
               CPJ-11 NETL         96       0.011       95.775         1.000
               CPJ-12 NETL         96       0.012       95.694         1.000
               CPJ-13 NETL         96       0.011       95.808         1.000
               CPJ-14 NETL         96       0.012       95.682         1.000
               CPJ-15 NETL         96       0.012       95.595         1.000
               CPJ-16 NETL         96       0.011       95.749         1.000
               CPJ-17 NETL         96       0.012       95.743         1.000
                CPJ-2 NETL         96       0.011       95.856         1.000
                CPJ-3 NETL         96       0.011       95.862         1.000
                CPJ-4 NETL         96       0.012       95.742         1.000
                CPJ-5 NETL         96       0.013       95.641         1.000
                CPJ-6 NETL         96       0.012       95.513         0.999
                CPJ-7 NETL         96       0.014       95.102         0.999
               CPJ-7J NETL         96       0.012       95.768         1.000
               CPJ-8A NETL         96       0.012       95.674         1.000
                CPJ-9 NETL         96       0.011       95.885         1.000
         EPFL-316L_AB EPFL          2       0.503        2.000         1.000
   EPFL-316L-Al1.2_AB EPFL         24       0.045       23.966         1.000
EPFL-316L-Al1.5_A1200 EPFL          1       1.000        1.000         1.000
 EPFL-316L-Al1.5_A800 EPFL          1       1.000        1.000         1.000
   EPFL-316L-Al1.5_AB EPFL          2       0.501        2.000         1.000
EPFL-316L-Al1.8_A1200 EPFL          6       0.177        5.993         1.000
 EPFL-316L-Al1.8_A600 EPFL          6       0.174        5.988         0.999
 EPFL-316L-Al1.8_A800 EPFL          1       1.000        1.000         1.000
               P92HBN NETL         96       0.012       95.802         1.000
               P92LBN NETL         96       0.012       95.584         1.000
               P92STD NETL         96       0.013       95.683         1.000
                  TAF NETL         96       0.012       95.745         1.000
```

Top-3 patches per bag:

- CPJ-1: 13.png@(2,259) 0.013; 15.png@(4,37) 0.013; 4.png@(226,259) 0.012
- CPJ-10: 22.png@(226,259) 0.012; 11.png@(2,259) 0.012; 4.png@(2,35) 0.012
- CPJ-11: 44.png@(226,35) 0.011; 6.png@(226,259) 0.011; 7.png@(226,35) 0.011
- CPJ-12: 21.png@(227,36) 0.012; 13.png@(3,36) 0.012; 2.png@(2,259) 0.012
- CPJ-13: 15.png@(226,259) 0.011; 24.png@(226,35) 0.011; 10.png@(2,35) 0.011
- CPJ-14: 6.png@(2,35) 0.012; 23.png@(226,258) 0.012; 3.png@(226,35) 0.012
- CPJ-15: 13.png@(226,259) 0.012; 8.png@(2,35) 0.012; 5.png@(226,259) 0.012
- CPJ-16: 17.png@(2,259) 0.011; 20.png@(2,35) 0.011; 23.png@(2,259) 0.011
- CPJ-17: 14.png@(3,36) 0.012; 8.png@(2,259) 0.011; 17.png@(227,36) 0.011
- CPJ-2: 1.png@(2,35) 0.011; 6.png@(2,259) 0.011; 10.png@(226,35) 0.011
- CPJ-3: 21.png@(226,35) 0.011; 17.png@(2,35) 0.011; 4.png@(2,35) 0.011
- CPJ-4: 14.png@(226,35) 0.012; 9.png@(226,35) 0.012; 1.png@(226,35) 0.012
- CPJ-5: 7.png@(2,35) 0.013; 12.png@(2,35) 0.012; 14.png@(227,260) 0.012
- CPJ-6: 7.png@(3,260) 0.012; 16.png@(3,36) 0.012; 1.png@(2,259) 0.012
- CPJ-7: 9.png@(226,259) 0.014; 5.png@(2,259) 0.014; 15.png@(2,35) 0.013
- CPJ-7J: 8.png@(226,259) 0.012; 9.png@(226,35) 0.011; 4.png@(2,35) 0.011
- CPJ-8A: 6.png@(2,259) 0.012; 24.png@(226,259) 0.012; 14.png@(226,259) 0.012
- CPJ-9: 8.png@(227,260) 0.011; 20.png@(2,35) 0.011; 12.png@(2,259) 0.011
- EPFL-316L_AB: epfl:EPFL-316L_AB@(83,284) 0.503; epfl:EPFL-316L_AB@(83,60) 0.497
- EPFL-316L-Al1.2_AB: epfl:EPFL-316L-Al1.2_AB@(712,486) 0.045; epfl:EPFL-316L-Al1.2_AB@(264,262) 0.045; epfl:EPFL-316L-Al1.2_AB@(488,486) 0.044
- EPFL-316L-Al1.5_A1200: epfl:EPFL-316L-Al1.5_A1200@(28,91) 1.000
- EPFL-316L-Al1.5_A800: epfl:EPFL-316L-Al1.5_A800@(28,91) 1.000
- EPFL-316L-Al1.5_AB: epfl:EPFL-316L-Al1.5_AB@(83,60) 0.501; epfl:EPFL-316L-Al1.5_AB@(83,284) 0.499
- EPFL-316L-Al1.8_A1200: epfl:EPFL-316L-Al1.8_A1200@(20,244) 0.177; epfl:EPFL-316L-Al1.8_A1200@(244,468) 0.171; epfl:EPFL-316L-Al1.8_A1200@(20,20) 0.166
- EPFL-316L-Al1.8_A600: epfl:EPFL-316L-Al1.8_A600@(279,294) 0.174; epfl:EPFL-316L-Al1.8_A600@(279,70) 0.173; epfl:EPFL-316L-Al1.8_A600@(279,518) 0.172
- EPFL-316L-Al1.8_A800: epfl:EPFL-316L-Al1.8_A800@(18,77) 1.000
- P92HBN: 23.png@(226,259) 0.012; 16.png@(226,259) 0.011; 18.png@(2,35) 0.011
- P92LBN: 18.png@(227,36) 0.012; 1.png@(226,259) 0.012; 22.png@(227,36) 0.012
- P92STD: 5.png@(226,259) 0.013; 14.png@(2,35) 0.012; 6.png@(226,35) 0.012
- TAF: 6.png@(226,35) 0.012; 3.png@(226,35) 0.011; 2.png@(226,35) 0.011
