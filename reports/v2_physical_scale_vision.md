# v2 Phase 1 Track B: physical-scale DINOv2 features

Frozen `facebook/dinov2-small` @ `ed25f3a` (CLS), patches 224 px at a fixed physical pixel size, max upscale 1.5x, per-image 1-99 % stretch, in-fold standardisation/PCA. microns_per_px and magnification set the resampling only; they are never model features (the UHCSDB scale probe is a leakage control).

**Benchmark 2 verdict: 0/2 primary tests significant after Holm.**
- all_32: -3.5 MPa macro MAE (20 heats better / 12 worse, 22/32 heats have patches), Wilcoxon p 0.062; shuffled-embedding control mean +1.1 MPa.
- clean_29: -1.7 MPa macro MAE (19 heats better / 10 worse, 19/29 heats have patches), Wilcoxon p 0.190; shuffled-embedding control mean +1.9 MPa.
- low_mag_all_22: -6.5 MPa macro MAE (14 heats better / 8 worse, 22/22 heats have patches), Wilcoxon p 0.063; shuffled-embedding control mean -2.9 MPa.
- low_mag_clean_19: -2.1 MPa macro MAE (12 heats better / 7 worse, 19/19 heats have patches), Wilcoxon p 0.312; shuffled-embedding control mean +2.1 MPa.
- Contrast confound: max |rho| of DINOv2 PCs vs raw image mean/std = 0.33 (image) / 0.43 (heat); v1 B1 stretch had 0.58 / 0.64, v1 `reordered` 0.28 / 0.47.

**Benchmark 1 (UHCSDB) not run:** the NIST original micrographs (hdl 11256/940) were unreachable (404/502 to scripts and browsers on 2026-12-15), and the only local copy failed the unscaled-image audit below.

## UHCSDB third-party copy audit

Copy: a Kaggle repackaging (`For Training/Cropped/Croppedmicrograph<ID>.png` + `new_metadata.xlsx`), paired by ID with the authors' metadata (github.com/bdecost/uhcsdb, `data/uhcs-metadata.csv`). 961/961 IDs are official micrograph IDs. Frame sizes: {'481x645': 961} vs the documented 645 x 484 (645 x 446 after the 38 px data bar). Carbide isotropy over 24522 particles in 374 spheroidite images, mean ln(sigma_y/sigma_x): as_is -0.058, stretch_y_1.078 +0.002, squash_y_0.928 -0.112 (stretch/squash = positive controls of a 7.8 % vertical resample); as-is image-level cluster bootstrap 95% CI [-0.078, -0.039], SE 0.010, 10000 resamples of 374 images.

**Verdict: refuse.** frame size [(481, 645)] is not the documented (484, 645) (or 446 x 645 without the bar); carbides anisotropic: mean ln(sy/sx) -0.058 (tolerance 0.02). The horizontal scale bar cannot calibrate these images, so they are never used (`read_uhcs` also refuses any frame that is not 645 x 484).

## Coverage (images / patches kept per target scale)

```
dataset  target_um_per_px         label  images  images_kept  patches
   NETL               0.5 100um_low_mag     526          526     2104
   NETL               0.5 10um_high_mag     311            0        0
```

## Benchmark 2: NETL yield strength, leave-one-heat-out

Base = 07 `base_comp` (17 elements + T). +DINOv2 = 8 PCs of heat-pooled patch embeddings, PCA fitted on training heats only. Heats without usable patches (HR at 0.5 um/px) get NaN. Primary = all_32, clean_29 (Holm over 2); low-mag rows descriptive. `p_vs_shuffled`: heat embeddings permuted (5 seeds; floor 0.167).

```
         setting  heats  heats_with_patches  base_MAE  dino_MAE  base_macro_MAE  dino_macro_MAE  d_macro(dino-base)  heats_improved  heats_worse  wilcoxon_p  ctrl_d_mean  p_vs_shuffled  holm_p(2 primary)
          all_32     32                  22 63.838386 61.018720       56.339896       52.836421           -3.503474              20           12    0.062217     1.126345       0.166667           0.124434
        clean_29     29                  19 37.448908 36.795082       36.833928       35.180433           -1.653495              19           10    0.190127     1.894232       0.166667           0.190127
  low_mag_all_22     22                  22 67.558613 63.288035       70.906917       64.368592           -6.538325              14            8    0.063419    -2.884041       0.166667                NaN
low_mag_clean_19     19                  19 30.396228 28.636747       35.362927       33.264366           -2.098560              12            7    0.312408     2.052038       0.166667                NaN
```

## Contrast confound diagnostic (low-mag NETL)

Spearman rho between DINOv2 PCs (fitted on all low-mag rows; diagnostic only) and the raw image body's mean/std.

```
level   n raw_stat  max_abs_rho  pc  p_uncorrected
image 526 raw_mean     0.303865   1   1.067204e-12
image 526  raw_std     0.334681   0   3.117913e-15
 heat  22 raw_mean     0.398080   3   6.652699e-02
 heat  22  raw_std     0.426313   1   4.787882e-02
```