# sharp-repair

Diffusion repair for single-image 3D Gaussian splatting — 10-623 course project
(Allen Zhou, Bo Zhang, Gabrielle Chen).

We render novel views from [SHARP](https://github.com/apple/ml-sharp), mask the pixels that
were occluded in the input, inpaint them with blended latent diffusion, and optionally
optimize the Gaussians' colors against the inpainted views.

Shared contracts (cameras, manifest, output layout, metrics CSV) are in
[docs/conventions.md](docs/conventions.md).

## Layout

| Path | What | Owner |
|---|---|---|
| `src/sharp_repair/data/` | loaders, cameras, scale alignment, pairs, bins | Allen |
| `src/sharp_repair/baseline/` | SHARP prediction + rendering at target pose | Bo |
| `src/sharp_repair/masking/` | disocclusion masks, coverage | Bo |
| `src/sharp_repair/inpaint/` | blended latent diffusion, backbones, sampling | Allen |
| `src/sharp_repair/optimize/` | Gaussian color optimization | Gabrielle |
| `src/sharp_repair/eval/` | metrics, masked metrics, diversity, aggregation | Allen |
| `src/sharp_repair/utils/` | paths (output layout), io, s3, seed, logging | shared |
| `configs/` | data / eval / inpaint / exp YAMLs | |
| `scripts/` | entry points: data download, each stage, evaluation, tables, AWS | |
| `third_party/ml-sharp/` | SHARP, git submodule pinned at `aed6527` | |

## Setup

```bash
git clone --recurse-submodules git@github.com:<org>/sharp-repair.git
cd sharp-repair
uv venv --python 3.13 .venv && source .venv/bin/activate
uv pip install -e third_party/ml-sharp
uv pip install -e ".[eval,inpaint,dev]"
pre-commit install
pytest
```

SHARP checkpoint: put `sharp_2572gikvuh.pt` in `checkpoints/` (gitignored), or let
`scripts/aws/bootstrap.sh` download it. gsplat rendering needs CUDA.

## Data

```bash
bash scripts/data/download_tnt.sh
bash scripts/data/download_dl3dv.sh
python scripts/data/build_manifest.py --data configs/data/tnt.yaml   --out manifests/tnt.jsonl
python scripts/data/build_manifest.py --data configs/data/dl3dv.yaml --out manifests/dl3dv.jsonl
```

See [docs/data.md](docs/data.md).

## Experiments

```bash
# 1. Baseline (Condition 1) — see docs/aws.md for the instance setup
python scripts/data/build_manifest.py --data configs/data/tnt.yaml --data-root ~/data/tnt --out manifests/tnt.jsonl
python scripts/run_sharp.py pairs --manifest manifests/tnt.jsonl --data-root ~/data/tnt --out outputs/exp1_tnt/sharp
python scripts/evaluate.py --manifest manifests/tnt.jsonl --data-root ~/data/tnt --out-dir outputs/exp1_tnt
# Disocclusion masks (Step 1) for every pair with a SHARP render
python scripts/run_masks.py --manifest manifests/dl3dv_v1.jsonl --data-root ~/data/dl3dv \
    --sharp-dir outputs/exp1_dl3dv/sharp --out outputs/exp1_dl3dv/masks
# Triplets (V1, V2, V3) for the three-view protocol (Experiment 4), from the masks above
python scripts/select_triplets.py --manifest manifests/dl3dv_v1.jsonl \
    --sharp-dir outputs/exp1_dl3dv/sharp --masks-dir outputs/exp1_dl3dv/masks \
    --out outputs/exp4_triplets/selection \
    --triplets outputs/exp4_triplets/selection/dl3dv_v1_triplets.jsonl --data-root ~/data/dl3dv
# 2. 2D inpainting (Condition 2): SD-1.5 inpainting in our blended-LDM loop (latent_dilate 0), K=2, all pairs.
#    Reads <sharp_dir>/render.png and <masks_dir>/mask_disocc.png from the exp config.
python scripts/run_inpaint.py --exp configs/exp/exp2_inpaint_2d.yaml --data-root ~/data/dl3dv
# 3. Sample diversity: K=8 on 30 pairs per bin (samples 0-1 use Experiment 2's seeds)
python scripts/run_inpaint.py --exp configs/exp/exp3_diversity.yaml --data-root ~/data/dl3dv
# 4. Color optimization. Condition 3 on pairs: each target scored held out of the optimization
python scripts/run_color_opt.py --exp configs/exp/exp4_color_opt.yaml --data-root ~/data/dl3dv
#    Experiment 4 on triplets (per_v3 best): sharp / floor / Telea / ours / oracle fills of V2, scored at V3
python scripts/run_exp4.py --exp configs/exp/exp4_color_opt.yaml --data-root ~/data/dl3dv
python scripts/exp4_tables.py outputs/exp4_triplets/color_opt

python scripts/make_tables.py outputs/*/metrics.csv
python scripts/make_figures.py outputs/*/metrics.csv
```

## Workflow

- Work on a branch and open a PR into `main`; run `pytest` locally before merging.
- Data, outputs, checkpoints and `*.ply`/`*.pt` never go in git; they live on S3 (`scripts/aws/`).
- Stub tests are marked `xfail(raises=NotImplementedError)`; remove the marker when you implement the module.
