# Shared conventions

Agree on these before writing stage code. Changing any of them needs sign-off from all three of us.

## Cameras

- **Convention:** OpenCV — x right, y down, z forward. Same as SHARP.
- **Extrinsics:** 4×4 world-to-camera (`w2c`).
- **Intrinsics:** 3×3 `K` in pixels. SHARP's renderer takes a 4×4 padded version (`cameras.k_to_4x4`).
- Every loader converts to this convention at load time. Official T&T `.log` files are camera-to-world: invert them.
- SHARP assumes `fx ≈ fy` (within 1%) and a centered principal point; `cameras.check_sharp_intrinsics` enforces this.
- SHARP's Gaussians live in the source camera frame (identity extrinsics). Target extrinsics for rendering: `T = w2c_tgt @ inv(w2c_src)`.

## Units

Meters, after scale alignment. Translation bins only mean something in metric units.

## Color

- Images on disk: sRGB uint8. `predict_image` expects 0–255 RGB.
- SHARP Gaussians are linear RGB. Render with `GSplatRenderer(color_space="linearRGB")`; its output is sRGB.

## Pair manifest — `manifests/<name>.jsonl`

One JSON object per line, defined by `sharp_repair.data.pairs.Pair`:

| Field | Type | Notes |
|---|---|---|
| `pair_id` | str | `<dataset>__<scene>__<src_frame>__<tgt_frame>` (`make_pair_id`) |
| `dataset` | str | `tnt` or `dl3dv` |
| `scene` | str | |
| `src_frame`, `tgt_frame` | str | frame name (image stem) |
| `K_src`, `K_tgt` | 3×3 list | pixels |
| `w2c_src`, `w2c_tgt` | 4×4 list | OpenCV, metric |
| `scale` | float | factor that took the raw reconstruction to meters |
| `translation_m` | float | distance between camera centers |
| `bin` | str or null | e.g. `"0.25-0.50"` from `configs/eval/bins.yaml` |
| `H`, `W` | int | image size |

`manifests/dl3dv_v1.jsonl` is frozen after the coverage filter. Never edit a frozen manifest — make `_v2`.

## Output layout

```
outputs/<exp>/<stage>/<pair_id>/
    gaussians.ply     render.png     alpha.npy     depth.npy
    mask_disocc.png   inpaint_<k>.png
outputs/<exp>/metrics.csv
```

Stages: `sharp`, `masks`, `inpaint_<backbone>`, `color_opt`. Use `sharp_repair.utils.paths`, not hand-built paths.

`inpaint_<backbone>/<pair_id>/` holds `inpaint_<k>.png` (sRGB uint8 at render resolution; pixels
outside `mask_disocc.png` are bit-for-bit the render), `mask_gen.png` (the generated latent cells:
the mask max-pooled to 1/8 and dilated by `latent_dilate` cells, 0 for Exp 2/3 since Exp 3b; only
pixels inside `mask_disocc` keep generated content)
and `meta.json` (backbone, pinned revision, per-sample seeds; written last). Sample k uses seed
`pair_seed(pair_id, seed) + k`, so runs with different K share their first samples (bit-exact on
CPU; on GPU up to numerics that vary with batch size, max 6/255 per pixel between Exp 2 and 3).
The same tree mirrors to `s3://<bucket>/outputs/` (`scripts/aws/sync_up.sh`).

## Disocclusion masks

`outputs/<exp>/masks/<pair_id>/mask_disocc.png` (uint8, 255 = masked), from `scripts/run_masks.py`
with the parameters in `configs/eval/masks.yaml`. A target pixel is masked when a Gaussian covers it
(alpha >= 0.01, the same threshold as the uncovered-pixel rule) and no source pixel, forward-splatted
with SHARP's source-view depth, lands on it at the depth the target render shows
(`masking/forward_splat.py`). Masked pixels outside the source frustum are included; they were never
observed either. `labels.png` separates them: 0 observed, 1 disoccluded, 2 disoccluded outside the
source frustum, 3 uncovered.

## Triplets (three-view protocol)

One JSON object per line, defined by `sharp_repair.data.triplets.Triplet`, written by
`scripts/select_triplets.py` with `configs/eval/triplets.yaml`. V2 and V3 are both targets of the
scene's source V1 in the pair manifest; a triplet names its two pairs (`pair_v2`, `pair_v3`) and
takes cameras, renders, masks and GT from them. `triplet_id` is
`<dataset>__<scene>__<v1>__<v2>__<v3>`. `bin` is the V1 -> V3 translation bin. Both masks are
relative to V1, so V3 is scored inside `masks/<pair_v3>/mask_disocc.png`.

## Metrics CSV

One row per pair × condition × region (× sample for generative conditions), defined by
`sharp_repair.eval.aggregate.MetricRow`. Conditions: `sharp`, `inpaint2d`, `colopt3d`.
Regions: `full`, `disocc` (labels 1+2, `mask_disocc.png`), `occl` (label 1: occlusion inside the
source frustum, no border strips). `aggregate.py` is the only code that turns rows into tables.
Rows are written by `scripts/score_regions.py` as `outputs/<exp>/metrics_<condition>[_<backbone>].csv`
(next to `kid_*.csv` and, for K > 1, `diversity_*.csv`); `outputs/exp1_dl3dv/metrics.csv` is the
earlier full-view-only Exp 1 file.

## Masked metrics

Decided 2026-12-01 (replaces the midway report's bbox crop: masks touch both image borders, so
the bbox is the whole image for the median pair and a whole-image score is diluted by mask area).
Rule in `eval/regions.py`, parameters in `configs/eval/metrics.yaml`:

- Uncovered pixels (alpha < 0.01): copy GT into the prediction, for every condition.
- The composite (prediction inside the region, GT outside) is what gets scored.
- LPIPS (Alex, VGG): the spatial LPIPS map averaged over the region's pixels.
- DISTS, SSIM, KID, no-reference score: 128-px patches on a 64-px grid (plus patches flush with
  the right/bottom borders) with >= 10% of the patch in the region; per-pair mean over patches.
  KID pools patches per bin (prediction vs. GT patches at the same places).
- PSNR: over the region's pixels.
- Secondary: `lpips_*_comp`, `dists_comp` score the whole-image composite.
- Generative conditions: one row per sample; tables report the mean over samples, Exp 3 adds
  best-of-K, mean pairwise LPIPS among samples and per-pixel variance (same pixel rule).
- Comparisons: per-pair difference to SHARP, mean with a 95% CI from resampling scenes, and the
  win rate (share of pairs where the condition is better).
