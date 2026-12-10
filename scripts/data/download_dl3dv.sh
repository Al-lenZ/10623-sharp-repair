#!/usr/bin/env bash
# Download DL3DV-140 benchmark (960P) from Hugging Face to local disk, then push to
# s3://$SHARP_BUCKET/raw/dl3dv/. Accept the dataset terms on HF first.
set -euo pipefail
DEST=${1:-data/raw/dl3dv}
mkdir -p "$DEST"

# TODO(Allen): python download.py --odir "$DEST" --subset full --only_level4 --clean_cache
# TODO(Allen): assert scene count == 140
echo "download_dl3dv.sh: not implemented yet" >&2
exit 1

# aws s3 sync "$DEST" "s3://${SHARP_BUCKET}/raw/dl3dv/"
