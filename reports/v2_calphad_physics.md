# v2 Phase 1 Track A: CALPHAD equilibrium phase features

MatCalc mc_fe v2.059 TDB (ODbL) via pycalphad; config `84cd86e90a135e7d`; seeds [0, 1, 2, 3, 4]. steel_pp broad_base: 10-fold GroupKFold by `source_id` (06/07 folds), paired Wilcoxon on per-paper MAE. NETL: leave-one-heat-out, paired Wilcoxon on per-heat MAE. 09 imports 06/07 unchanged and asserts it reproduces 07's base models exactly.

**Verdict: 0/3 pre-specified tests significant after Holm.** CALPHAD phase fractions do not measurably improve either benchmark.
- steel_pp broad_base|base_comp_ht_tmp: -0.7 MPa macro MAE (159 papers better / 154 worse), Wilcoxon p 0.642, Holm 0.762; M1.5 physics_7 on the same base: -3.1 MPa, p 0.210.
- NETL all_32: -8.1 MPa macro MAE (19 heats better / 13 worse), Wilcoxon p 0.129, Holm 0.386; M1.5 physics_7 on the same base: -12.3 MPa, p 0.007.
- NETL clean_29: -4.0 MPa macro MAE (16 heats better / 13 worse), Wilcoxon p 0.381, Holm 0.762; M1.5 physics_7 on the same base: -6.8 MPa, p 0.455.
- Permuted-CALPHAD control: the real features beat every permutation where p_vs_permuted = 0.167, which is the floor for 5 controls (a weak bar: permuted heat-level features also make trees overfit).
- NETL has no heat-treatment text: T_high is always 1050 C and T_low is the test temperature for 62% of rows, so the NETL CALPHAD block is a fixed nonlinear function of composition and test T, both already model inputs.

## Primary tests (Holm over 3)

Base: steel_pp = composition + T + HT + TMP (07 `base_comp_ht_tmp`); NETL = 17 elements + T (07 `base_comp`). +CALPHAD = 10 bucketed phase fractions at T_high and T_low. `p_vs_permuted`: CALPHAD rows permuted (5 seeds), (1 + #controls at least as good) / (1 + n).

```
 dataset                     setting  unit  n_rows  n_units  base_MAE  calphad_MAE  base_macro_MAE  calphad_macro_MAE  base_RMSE  calphad_RMSE  base_R2  calphad_R2  d_macro(calphad-base)  units_improved  units_worse  wilcoxon_p  ctrl_d_mean  ctrl_d_best  p_vs_permuted  holm_p(3 primary)  m15_physics7_d_macro  m15_physics7_p
steel_pp broad_base|base_comp_ht_tmp paper    1482      313  238.5967     237.4861        242.1651           241.4484   313.1340      312.0437   0.4389      0.4428                -0.7166             159          154      0.6422       2.1919       1.6598         0.1667             0.7617               -3.1186          0.2100
    NETL                      all_32  heat     250       32   63.8384      55.3790         56.3399            48.2732   104.5004       94.5657   0.7952      0.8323                -8.0667              19           13      0.1288       4.5897       2.8159         0.1667             0.3863              -12.2647          0.0069
    NETL                    clean_29  heat     214       29   37.4489      33.6615         36.8339            32.8037    55.1228       48.1753   0.9251      0.9428                -4.0302              16           13      0.3808       1.4111      -0.7916         0.1667             0.7617               -6.7551          0.4549
```

## Secondary (descriptive)

```
 dataset                                     setting  unit  n_rows  n_units  base_MAE  calphad_MAE  base_macro_MAE  calphad_macro_MAE  base_RMSE  calphad_RMSE  base_R2  calphad_R2  d_macro(calphad-base)  units_improved  units_worse  wilcoxon_p  ctrl_d_mean  ctrl_d_best  p_vs_permuted
steel_pp broad_base|comp_physics_ht_tmp (M1.5 model) paper    1482      313   236.913      237.227        239.6056           239.7072   313.5661      313.7842   0.4374      0.4365                 0.1017             149          164       0.572       2.3069       1.5467         0.1667
```

## Coverage

```
            dataset  rows  unique_keys  pct_calphad_ok  no_composition(C/Mn missing)  nonconverged  timeout  error  rows_at_element_cap  T_high_from_aust_T_pct  T_low_from_temper_or_age_pct  T_low_from_test_T_pct  T_low_below_TDB_range(<673K)  median_s_per_key
steel_pp broad_base  1482          678           94.26                            50            35        0      0                   75                   55.33                         32.66                    2.7                           136              8.14
               NETL   250          133           98.80                             3             0        0      0                  223                    0.00                          0.00                   62.4                             9             18.55
```

## Median CALPHAD features per steel family (broad_base, unique states, converged)

```
            steel_family  cph_bcc_frac_hi  cph_fcc_frac_hi  cph_carbide_frac_hi  cph_laves_frac_hi  cph_other_precip_frac_hi  cph_bcc_frac_lo  cph_fcc_frac_lo  cph_carbide_frac_lo  cph_laves_frac_lo  cph_other_precip_frac_lo  n_states
              ahss_mn_si              0.0            1.000                0.000                0.0                       0.0            0.906            0.000                0.037               0.00                     0.000       369
    austenitic_stainless              0.0            0.997                0.002                0.0                       0.0            0.003            0.771                0.010               0.00                     0.101       157
        carbon_low_alloy              0.0            1.000                0.000                0.0                       0.0            0.964            0.000                0.031               0.00                     0.000       712
 ferritic_martensitic_cr              0.0            0.996                0.001                0.0                       0.0            0.890            0.000                0.025               0.00                     0.090        59
high_alloy_tool_maraging              0.0            0.992                0.008                0.0                       0.0            0.934            0.000                0.056               0.01                     0.000        22
```

## Phase -> bucket audit (keys in this run containing the phase)

Produced by `bucket_phase_fractions`; unknown names fall into other_precip_frac, LIQUID is dropped.

```
      phase            bucket  keys_hi  keys_lo
     BCC_A2          bcc_frac       54      739
  FCC_A1#MX      carbide_frac      400      446
  CEMENTITE      carbide_frac        5      290
       M7C3      carbide_frac        3      279
      M23C6      carbide_frac        5      264
 HCP_A3#M2X      carbide_frac        3       52
       M3C2      carbide_frac        0       30
         WC      carbide_frac        0       26
     K_CARB      carbide_frac        1       23
        M6C      carbide_frac       12        9
     FCC_A1          fcc_frac      792      216
LAVES_PHASE        laves_frac        3      176
    ALN_EQU other_precip_frac       83       99
        ZET other_precip_frac        1       99
      SIGMA other_precip_frac        0       90
    G_PHASE other_precip_frac        0       52
      MNS_Q other_precip_frac       25       24
     BCC_B2 other_precip_frac        0       18
        M3P other_precip_frac        0       16
     MNSIN2 other_precip_frac        0       12
        ETA other_precip_frac        0        6
    BETA_MN other_precip_frac        0        3
  CR3NI2SIN other_precip_frac        1        2
       TIB2 other_precip_frac        2        2
       MNNI other_precip_frac        0        2
        M2B other_precip_frac        1        1
   ALPHA_MN other_precip_frac        0        1
      SI3N4 other_precip_frac        0        1
```

## Set-up and caveats

- Elements: C and N whenever reported, other elements > 0.02 wt%, at most 10 alloying elements; Fe balance. Rows without C or Mn get NaN features. NETL uses the same 17 elements as steel_pp.

- T_high = austenitising/solution T else 1050 C; T_low = tempering, else ageing, else test T > 300 C, else 600 C.

- Excluded phases: ALN, BCC_DISL, DIAMOND_A4, GRAPHITE, H_BCC. MX / M2X are FCC_A1 / HCP_A3 composition sets with x(C+N) > 0.25.

- Equilibrium fractions (mole fraction of atoms) ignore kinetics: T_low features describe driving forces (sigma/Laves in stainless steels at 600 C), not the measured microstructure.

- Failed equilibria are NaN (XGBoost missing), never 0.
