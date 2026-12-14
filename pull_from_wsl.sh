#!/usr/bin/env bash
# Copy review artifacts produced in WSL (02_extract_grains.py and later) back to the Windows checkout.
# Run from Windows:  wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/steel-yield-ai/pull_from_wsl.sh
set -euo pipefail
SRC="$HOME/steel-yield-ai/data"
DST=/mnt/c/dev/steel-yield-ai/data
for f in grain_features.csv heat_grain_features.csv audit_10um_high_mag.png audit_100um_low_mag.png embeddings_micronet_stretch.npz embeddings_micronet_histmatch.npz embeddings_micronet_reordered.npz; do
  if [ -f "$SRC/$f" ]; then cp "$SRC/$f" "$DST/$f"; fi
done
[ -d "$SRC/overlays" ] && rsync -a --delete "$SRC/overlays/" "$DST/overlays/"
[ -d "$HOME/steel-yield-ai/models" ] && rsync -a "$HOME/steel-yield-ai/models/" /mnt/c/dev/steel-yield-ai/models/
echo "pulled -> $DST: $(ls "$DST"/*grain_features.csv "$DST"/audit_*.png 2>/dev/null | wc -l) files, $(find "$DST/overlays" -type f 2>/dev/null | wc -l) overlays"
