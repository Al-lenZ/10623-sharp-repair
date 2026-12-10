#!/usr/bin/env bash
# Push local outputs/ and manifests/ to S3. Run after every job.
set -euo pipefail
: "${SHARP_BUCKET:?Set SHARP_BUCKET}"
aws s3 sync outputs/ "s3://${SHARP_BUCKET}/outputs/"
aws s3 sync manifests/ "s3://${SHARP_BUCKET}/manifests/"
