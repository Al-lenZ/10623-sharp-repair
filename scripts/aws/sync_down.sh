#!/usr/bin/env bash
# Pull manifests/ and (optionally) one experiment's outputs from S3.
# Usage: bash scripts/aws/sync_down.sh [exp_name]
set -euo pipefail
: "${SHARP_BUCKET:?Set SHARP_BUCKET}"
aws s3 sync "s3://${SHARP_BUCKET}/manifests/" manifests/
if [ $# -ge 1 ]; then
  aws s3 sync "s3://${SHARP_BUCKET}/outputs/$1/" "outputs/$1/"
fi
