#!/usr/bin/env bash
# One-way push of code + data from the Windows checkout (source of truth) into the WSL working copy.
# Run from Windows:  wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/steel-yield-ai/sync_to_wsl.sh
# WSL keeps its own .venv and models/; never edit src/ or data/ inside WSL (this overwrites them).
set -euo pipefail
SRC=/mnt/c/dev/steel-yield-ai
DST="$HOME/steel-yield-ai"
mkdir -p "$DST/data/raw_images" "$DST/data/clean_images" "$DST/data/external" "$DST/models"

rsync -a --exclude '__pycache__' "$SRC/src/" "$DST/src/"
rsync -a "$SRC/CLAUDE.md" "$SRC/requirements.txt" "$SRC/sync_to_wsl.sh" "$DST/"
rsync -a "$SRC/data/raw_images/" "$DST/data/raw_images/"
[ -d "$SRC/data/grain_masks" ] && rsync -a "$SRC/data/grain_masks/" "$DST/data/grain_masks/"
# external tabular datasets (steelbench/, steel_pp_v1/): input-only, no --delete so nothing made in WSL is wiped
[ -d "$SRC/data/external" ] && rsync -a "$SRC/data/external/" "$DST/data/external/"
# derived by 01_preprocess.py on Windows: mirror exactly so stale crops can't linger
rsync -a --delete "$SRC/data/clean_images/" "$DST/data/clean_images/"
# input CSVs only; 02+ outputs (grain_features*.csv, overlays, audit PNGs) are made in WSL -> pull_from_wsl.sh
rsync -a --include 'tensile*.csv' --include 'metadata.csv' --include 'scale_bar_overrides.csv' --exclude '*' \
  "$SRC/data/" "$DST/data/"

echo "synced -> $DST: $(find "$DST/data/raw_images" -type f | wc -l) raw, $(find "$DST/data/clean_images" -type f | wc -l) clean images, $(ls "$DST/src" | wc -l) src files"
