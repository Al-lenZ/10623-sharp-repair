#!/usr/bin/env bash
# Second-backbone jobs, run on the instance inside tmux:  bash scripts/aws/backbone_jobs.sh <stage> <sd2|sdxl>
#   smoke : 12 pairs (4 per bin), K=2, scored next to sd15_dil0 on the same pairs
#   exp2  : 722 pairs, K=2, scored, uploaded
#   exp3  : 90 pairs, K=8, scored, uploaded
#   exp4  : floor, ours (this backbone's Exp 2 fills) and oracle on the 467 triplets, uploaded
# Uploads name exact folders/files: never sync_up.sh on sharp-masks-tmp (stale outputs from 11-24).
set -euo pipefail
source ~/.sharp_env && source ~/venvs/sharp/bin/activate
cd ~/sharp-repair
S3=s3://${SHARP_BUCKET}/outputs
NAME=${2:?backbone name: sd2 or sdxl}
BB=configs/inpaint/${NAME}_inpaint.yaml
COMMON=(--manifest manifests/dl3dv_v1.jsonl --data-root ~/data/dl3dv
        --sharp-dir outputs/exp1_dl3dv/sharp --masks-dir outputs/exp1_dl3dv/masks)

case "$1" in
smoke)
  python scripts/run_inpaint.py --exp configs/exp/exp2_inpaint_2d.yaml --backbone $BB \
    --pairs-per-bin 4 --out-root ~/smoke_${NAME} --data-root ~/data/dl3dv --panels 12
  python scripts/score_regions.py "${COMMON[@]}" --condition inpaint2d --backbone ${NAME} \
    --pred-dir ~/smoke_${NAME}/exp2_inpaint_2d/inpaint_${NAME} --out-dir ~/smoke_${NAME} --samples 2
  aws s3 sync ~/smoke_${NAME} "$S3/smoke/${NAME}_2026-12-07/"
  ;;
exp2)
  python scripts/run_inpaint.py --exp configs/exp/exp2_inpaint_2d.yaml --backbone $BB \
    --data-root ~/data/dl3dv 2>&1 | tee outputs/exp2_inpaint_2d/inpaint_${NAME}_run.log
  python scripts/score_regions.py "${COMMON[@]}" --condition inpaint2d --backbone ${NAME} \
    --pred-dir outputs/exp2_inpaint_2d/inpaint_${NAME} --out-dir outputs/exp2_inpaint_2d --samples 2
  aws s3 sync outputs/exp2_inpaint_2d/inpaint_${NAME} "$S3/exp2_inpaint_2d/inpaint_${NAME}/"
  for f in outputs/exp2_inpaint_2d/*_inpaint2d_${NAME}.* outputs/exp2_inpaint_2d/inpaint_${NAME}_run.log; do
    aws s3 cp "$f" "$S3/exp2_inpaint_2d/"; done
  ;;
exp3)
  python scripts/run_inpaint.py --exp configs/exp/exp3_diversity.yaml --backbone $BB \
    --data-root ~/data/dl3dv 2>&1 | tee outputs/exp3_diversity/inpaint_${NAME}_run.log
  python scripts/score_regions.py "${COMMON[@]}" --condition inpaint2d --backbone ${NAME} \
    --pred-dir outputs/exp3_diversity/inpaint_${NAME} --out-dir outputs/exp3_diversity --samples 8
  aws s3 sync outputs/exp3_diversity/inpaint_${NAME} "$S3/exp3_diversity/inpaint_${NAME}/"
  for f in outputs/exp3_diversity/*_inpaint2d_${NAME}.* outputs/exp3_diversity/inpaint_${NAME}_run.log; do
    aws s3 cp "$f" "$S3/exp3_diversity/"; done
  ;;
exp4)
  python scripts/run_exp4.py --inpaint-dir outputs/exp2_inpaint_2d/inpaint_${NAME} \
    --conditions floor,ours,oracle --out outputs/exp4_triplets/color_opt_${NAME} 2>&1 \
    | tee outputs/exp4_triplets/color_opt_${NAME}_run.log
  python scripts/exp4_tables.py outputs/exp4_triplets/color_opt_${NAME}
  aws s3 sync outputs/exp4_triplets/color_opt_${NAME} "$S3/exp4_triplets/color_opt_${NAME}/"
  aws s3 cp outputs/exp4_triplets/color_opt_${NAME}_run.log "$S3/exp4_triplets/"
  ;;
*) echo "usage: $0 smoke|exp2|exp3|exp4"; exit 1 ;;
esac
echo "DONE $1 $(date)"
