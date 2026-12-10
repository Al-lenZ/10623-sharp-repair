#!/usr/bin/env bash
# Download the 7 T&T training scenes (nerfbaselines) + official poses/alignment files,
# then push to s3://$SHARP_BUCKET/raw/tnt/.
set -euo pipefail
DEST=${1:-data/raw/tnt}
mkdir -p "$DEST"

# TODO(Allen): huggingface-cli download nerfbaselines/nerfbaselines-data --repo-type dataset \
#   --include "tanksandtemples/<scene>/*" --local-dir "$DEST"
# TODO(Allen): fetch official Camera Poses + Alignment files from tanksandtemples.org
echo "download_tnt.sh: not implemented yet" >&2
exit 1

# aws s3 sync "$DEST" "s3://${SHARP_BUCKET}/raw/tnt/"
