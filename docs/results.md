# Results

## Experiment 1 — T&T replication

Run 2026-11-18 on g6.xlarge (L4): released checkpoint `sharp_2572gikvuh.pt`, ml-sharp `aed6527`,
`manifests/tnt.jsonl` (512 pairs over all 7 scenes), full-resolution GT (~1958×1085). Outputs and
per-pair CSVs: `s3://sharp-repair-559169202307/outputs/exp1_tnt/`. Render: 67.5 min (470 unique
sources, 5.8 s predict each plus PLY save), 0 failures, no principal-point warnings.

| Scene | Pairs | DISTS (all) | DISTS (masked) | LPIPS-Alex (all) | LPIPS-Alex (masked) | LPIPS-VGG (all) | LPIPS-VGG (masked) | PSNR (masked, dB) | SSIM (masked) | Coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| Paper, T&T overall | — | 0.122 | — | 0.421 (backbone not stated) | — | — | — | — | — | — |
| **Ours, Overall** | 512 | 0.143 | **0.120** | **0.431** | 0.378 | 0.470 | 0.427 | 15.61 | 0.572 | 0.916 |
| Barn | 74 | 0.146 | 0.134 | 0.334 | 0.295 | 0.386 | 0.356 | 17.20 | 0.607 | 0.936 |
| Caterpillar | 47 | 0.160 | 0.143 | 0.517 | 0.482 | 0.549 | 0.520 | 14.02 | 0.429 | 0.929 |
| Church | 62 | 0.137 | 0.105 | 0.450 | 0.375 | 0.493 | 0.431 | 15.85 | 0.570 | 0.893 |
| Courthouse | 178 | 0.141 | 0.121 | 0.419 | 0.375 | 0.462 | 0.427 | 15.11 | 0.587 | 0.931 |
| Ignatius | 37 | 0.144 | 0.114 | 0.535 | 0.464 | 0.544 | 0.487 | 13.29 | 0.413 | 0.899 |
| Meetingroom | 59 | 0.144 | 0.111 | 0.401 | 0.321 | 0.447 | 0.378 | 18.17 | 0.715 | 0.872 |
| Truck | 55 | 0.140 | 0.114 | 0.466 | 0.413 | 0.495 | 0.453 | 15.00 | 0.556 | 0.917 |

"Masked" copies GT where alpha < 0.01 (the project rule); "all" scores every pixel. Coverage is
the fraction of target pixels with alpha > 0.5. DISTS_pytorch vs `piq.DISTS` on 20 pairs: mean
|diff| 0.020, r = 0.870.

By translation (masked, except the last column):

| Translation (m) | Pairs | DISTS | LPIPS-Alex | LPIPS-VGG | PSNR | Coverage | LPIPS-Alex (all) |
|---|---|---|---|---|---|---|---|
| 0–0.25 | 37 | 0.076 | 0.232 | 0.306 | 18.44 | 0.935 | 0.276 |
| 0.25–0.5 | 66 | 0.085 | 0.309 | 0.385 | 16.81 | 0.965 | 0.330 |
| 0.5–1 | 129 | 0.097 | 0.328 | 0.395 | 16.60 | 0.955 | 0.357 |
| 1–2 | 146 | 0.133 | 0.423 | 0.459 | 14.82 | 0.899 | 0.487 |
| > 2 | 134 | 0.160 | 0.450 | 0.478 | 14.15 | 0.868 | 0.534 |

Reading: the replication passes on both headline numbers, but not under a single pixel rule.
Masked DISTS (0.120) is 2% from the paper's 0.122; all-pixel LPIPS-Alex (0.431) is 2% from 0.421.
The other combinations sit just outside the 0.11–0.13 / 0.38–0.46 bands (all-pixel DISTS 0.143,
masked LPIPS-Alex 0.378). So the paper's protocol is likely between our two rules (e.g. a
different fill for uncovered pixels), or the two metrics were computed differently. AlexNet is the
LPIPS backbone that matches. The Ignatius-only LPIPS gap (0.484 masked) was a scene effect:
Ignatius is the second-worst scene for LPIPS, and the 7-scene average falls into the band.
Errors grow steadily with baseline; 55% of pairs are > 1 m (median 1.16 m).

### Deviations from the paper's protocol

- Depth overlap for pair selection approximated by reprojecting each frame's observed COLMAP
  points into the other frame, with no occlusion test, instead of LiDAR depth overlap. This is
  lenient and likely admits wider baselines than the paper's 60% rule. Given the numbers above,
  replacing it with LiDAR depth (Route C of the fetch plan) is no longer blocking.
- Images are nerfbaselines' undistorted copies, not the original frames.
- Metric alignment uses a trimmed Sim(3) fit. 38 Church frames and 120 Courthouse frames, where the
  nerfbaselines COLMAP rerun disagrees with the official poses by metres, are excluded from pair
  selection (see `docs/data.md`). The remaining frames align to 0.2–4.1 cm.
- PLYs saved once per source frame (`sharp/_sources/<scene>/<frame>.ply`), not per pair; each
  pair's `meta.json` records its path. Re-render with `GSplatRenderer(color_space=metadata.color_space)`.

### Update 2026-11-20: the match above is a coincidence

Our 512 pairs are much harder than the paper's. Paper App. D Fig. 6: 152 T&T pairs, mean baseline
0.37 m. Ours: mean 1.77 m, 55% over 1 m. Harder pairs push the score up, GT fill pulls it down,
and the two cancel out near 0.122.

So we drew a second set from the same candidate pool, with per-bin counts read from Fig. 6
(`scripts/data/build_paperdist_manifest.py`, 149 pairs, mean 0.35 m), and rendered it on an A10G.
Outputs: `s3://sharp-repair-559169202307/outputs/exp1_tnt_paperdist/`.

| | Pairs | Mean baseline | DISTS | LPIPS-Alex |
|---|---|---|---|---|
| Paper | 152 | 0.37 m | 0.122 | 0.421 |
| Ours, 512 pairs, all pixels | 512 | 1.77 m | 0.143 | 0.431 |
| Ours, paper distribution, all pixels | 149 | 0.35 m | 0.100 | 0.310 |
| Ours, paper distribution, masked | 149 | 0.35 m | 0.084 | 0.272 |

At matched difficulty we score better than the paper, so something else still differs (maybe the
undistorted images or the LPIPS setup). The paper does not say how uncovered pixels are scored.

Notes:
- LiDAR depth overlap (tried on Ignatius) was not stricter than our rule, because the GT cloud only
  covers the statue. That is why we matched the paper's distribution instead of its rule.
- The two ~75 m Courthouse pairs are real: the official trajectory jumps at frames 292 and 403.
- Cross-check: `scripts/crosscheck_metrics.py`, written separately from `evaluate.py`, matches
  `metrics.csv` and `metrics_allpixels.csv` on all 512 pairs (max diff 0.0002). Re-rendering 12
  pairs on an A10G gives 52.7 to 60.3 dB PSNR against the L4 renders.

### Earlier record: Ignatius only (superseded)

Before the other scenes' official files were fetched, all 512 pairs came from Ignatius: masked
DISTS 0.123, masked LPIPS-Alex 0.484, LPIPS-VGG 0.505, PSNR 12.93. That run's checks still hold
(identity re-render PSNR 34.1 dB; metric COLMAP-depth warp within 0.32 px; SHARP's depth on
Ignatius ≈ 0.68× metric, which is part of the zero-shot score, as in the paper's Table 1).
Outputs: `s3://sharp-repair-559169202307/outputs/exp1_tnt_ignatius_only/`, manifest
`manifests/tnt_ignatius_only.jsonl`.

## Experiment 1 — DL3DV Condition 1 by bin

Run 2026-11-18 on g6.xlarge (L4): released checkpoint, ml-sharp `aed6527`, frozen
`manifests/dl3dv_v1.jsonl` (722 pairs, 140 scenes; protocol in `docs/data.md`), undistorted
960×540 GT. Render: 21 min for 834 candidates (141 sources, 5.8 s predict each), 0 failures.
Outputs, per-pair CSVs and figure: `s3://sharp-repair-559169202307/outputs/exp1_dl3dv/`; source
Gaussians for Bo and Gabrielle under `sharp/_sources/<scene>/<frame>.ply`.

Full view, alpha-masked (alpha < 0.01 copied from GT):

| Bin (m) | Pairs | Coverage | DISTS | LPIPS-Alex | LPIPS-VGG | PSNR (dB) | SSIM |
|---|---|---|---|---|---|---|---|
| 0.00–0.25 | 270 | 1.000 | 0.047 | 0.086 | 0.146 | 25.34 | 0.832 |
| 0.25–0.50 | 254 | 0.990 | 0.087 | 0.191 | 0.269 | 19.77 | 0.677 |
| 0.50–1.00 | 198 | 0.982 | 0.108 | 0.239 | 0.321 | 18.42 | 0.622 |
| All | 722 | 0.991 | 0.078 | 0.165 | 0.237 | 21.48 | 0.720 |

All pixels (no fill) differs by at most 0.005 in LPIPS and DISTS (0.5–1 m: DISTS 0.109,
LPIPS-Alex 0.244), because the coverage filter leaves ~99% of each target covered.
DISTS_pytorch vs `piq.DISTS` on 20 pairs: mean |diff| 0.011, r = 0.978.

![Metric vs translation](figures/exp1_dl3dv_metric_vs_translation.png)

Reading: error roughly triples from the first bin to the last (LPIPS-Alex 0.086 → 0.239, DISTS
0.047 → 0.108). Across scenes, 0.5–1 m LPIPS-Alex ranges 0.14–0.34 (10th–90th percentile of scene
means). These are lower than T&T's numbers at similar baselines because DL3DV targets are chosen
for high co-visibility with the source and filtered to ≥ 90% coverage, and translations use
SHARP's own depth scale. Disoccluded-region metrics wait for Bo's `mask_disocc.png`; the CSVs
already have the `region` column.

Deviations / choices to note:
- Images undistorted with `nerfstudio/transforms.json` (see `docs/data.md`); evaluating on
  `images_4` directly would mis-align by up to ~11 px at the corners.
- Coverage is over the whole target image, not in-frustum pixels only. This is stricter at large
  translation; 84 of the 112 drops are in the 0.5–1 m bin.
- One scene (`ec1e44d4dc`) has fx/fy 1.03% apart (logged in `_intrinsics_warnings.txt`).

## Step 1 — Disocclusion masks (DL3DV v1)

Run 2026-11-23 on g6.xlarge (L4): `scripts/run_masks.py` with `configs/eval/masks.yaml`
(depth_tol 0.05, 3×3 depth window, edge_tol 0.05, alpha_min 0.01) on all 722 pairs of
`manifests/dl3dv_v1.jsonl`, from the exp1 SHARP renders and source PLYs. 2.6 min, 0 failures.
Outputs: `s3://sharp-repair-559169202307/outputs/exp1_dl3dv/masks/<pair_id>/` (`mask_disocc.png`,
`labels.png`, `mask_meta.json`, `panel.jpg`).

| Bin (m) | Pairs | Masked % | In source frustum % | Outside source frustum % | Render err in mask | Render err observed | Median ratio |
|---|---|---|---|---|---|---|---|
| 0.00–0.25 | 270 | 5.9 | 1.8 | 4.1 | 0.065 | 0.028 | 2.26 |
| 0.25–0.50 | 254 | 15.4 | 5.1 | 10.3 | 0.100 | 0.056 | 1.77 |
| 0.50–1.00 | 198 | 18.5 | 7.4 | 11.2 | 0.111 | 0.067 | 1.63 |

Percentages are of the whole target image. Error is mean |render − GT| in sRGB [0, 1]; the ratio is
per pair. "Outside source frustum" pixels are covered by SHARP Gaussians that extend past the
source view; they were never observed, so they are in the mask (`labels.png` value 2).

Validation:
- Synthetic scenes with exact ray-cast ground truth (`tests/test_masking.py`): disocclusion strip
  width and side, a box side face the source sees edge-on (100% recovered; ~35% without the depth
  test), no cracks under 2.5× forward magnification, blended source edges. On gsplat renders of
  Gaussian scenes (`tests/test_masking_gsplat.py`): precision and recall > 0.95 within 2 px.
- Every source checked against itself (identity pose): masked fraction exactly 0 for all 140.
- Re-rendering targets from the saved PLY matches `depth.npy` to a median relative error of 1e-7.
- Masked pixels carry 1.6–2.3× the render error of observed pixels, and the warped source matches
  GT on observed pixels about as well as the render does (warp err 0.031 / 0.059 / 0.069 per bin),
  so the poses and warp line up.
- Sensitivity (70 pairs, mostly 0–0.25 m): depth_tol 0.02 / 0.05 / 0.10 gives 5.3 / 5.1 / 4.9%
  masked; a 1×1 depth window adds ~1.2 points of 1-px silhouette rims. Isolated components under
  10 px are 2.6% of in-frustum mask pixels.
- Known soft spot: glass and other reflective surfaces, where SHARP's depth is unreliable, get
  partly masked.

## Experiment 4 — triplet selection (DL3DV v1)

Run 2026-11-24 on g6.xlarge (L4): `scripts/select_triplets.py` with `configs/eval/triplets.yaml`
on `manifests/dl3dv_v1.jsonl`, from the exp1 SHARP PLYs and the Step 1 masks. 2 min, 0 failures.
Outputs: `s3://sharp-repair-559169202307/outputs/exp4_triplets/selection/`
(`dl3dv_v1_triplets.jsonl`, `candidates.csv` with every candidate and its rejection reason,
`summary.md`, 30 `panels/`). Not frozen into `manifests/` yet (see open questions).

Method. V2 and V3 are both targets of V1 in the pair manifest (≤ 6 per scene), so every view
already has a render, a mask and undistorted GT. Rendering is linear in the colours, so one
backward pass of `sum(mask * render)` with respect to the colours gives each Gaussian's share of
the alpha in V2's mask (`masking/attribution.py`). The tagged Gaussians are the fewest carrying
90% of it (median 15k of 1.2M). At V3 we render the tagged indicator as a colour: divided by the
alpha, that is the tagged share of each pixel. V3 is kept if pixels with share ≥ 0.5 cover ≥ 50%
of V3's mask, V3 is ≥ 0.15 m from V2, and both masks cover ≥ 1% of the image.

| Bin V1→V3 (m) | Triplets | Scenes | Distinct V2 | V2–V3 (m) | V3 mask % | Tag cover | V3 mask in source frustum | Tag cover, in-frustum part |
|---|---|---|---|---|---|---|---|---|
| 0.00–0.25 | 336 | 113 | 311 | 0.35 | 5.4 | 0.77 | 0.32 | 0.53 |
| 0.25–0.50 | 240 | 92 | 197 | 0.29 | 13.2 | 0.76 | 0.38 | 0.63 |
| 0.50–1.00 | 190 | 82 | 151 | 0.29 | 18.1 | 0.70 | 0.43 | 0.60 |

3,222 ordered (V2, V3) candidates over 140 scenes; rejected for tag cover 1,940, V2–V3 < 0.15 m
366, small V2 mask 86, small V3 mask 64. 766 kept over 123 scenes (median 6 per scene, max 15),
428 distinct V2 views (one Step 3 optimization each). With one V2 per V3 (`per_v3: best`):
467 triplets (170 / 159 / 138), 338 distinct V2.

Validation:
- Synthetic gsplat scenes (`tests/test_attribution_gsplat.py`): weights sum to the masked alpha,
  stay on the masked patch, are ~0 for fully occluded Gaussians; the share render is 1/0 on
  tagged/untagged patches and equals the alpha-normalised render when everything is tagged.
- Real data: |sum of weights − masked alpha| / masked alpha ≤ 7e-6 over all 689 V2 views.
- Of the tagged Gaussians' alpha at V3, a median 77% falls inside V3's mask: Gaussians hidden
  from V1 mostly land in V3's disoccluded region, as they should.
- Panels show the tagged share on the right structures (behind table legs, vases, foliage).

Open questions for the team:
- **Border strips dominate.** `mask_disocc.png` includes pixels outside the source frustum
  (labels 2). On average only 32–43% of a kept V3 mask is occlusion inside the source frustum,
  and in 42% of kept triplets it is under 25%. Those strips are easy to cover (tag cover 0.70–0.77
  overall vs. 0.53–0.63 on the in-frustum part), so the oracle and gap-closed numbers will be
  driven largely by extrapolation past the source's border rather than by occlusion. Options:
  score V3 on `labels == 1` too (cheap, no reselection), or select on in-frustum cover.
- **`per_v3: all` vs `best`.** `all` gives more triplets but up to 15 per scene; `best` keeps
  one per held-out view, like the pair manifest. The rule needs to be fixed before freezing
  `manifests/dl3dv_v1_triplets.jsonl`.

## Step 2 — Inpainting runs (Experiments 2 and 3)

SD-1.5 inpainting (`stable-diffusion-v1-5/stable-diffusion-inpainting` @ `8a4288a7`, fp16) in our
blended-LDM loop (`inpaint/blended_ldm.py`): DDIM 50 steps, empty prompt, guidance 1.0,
`latent_dilate` 1, pixels with alpha < 0.5 regenerated as context but not kept. One g6.xlarge
(L4), 2026-11-30. These runs (`inpaint_sd15`) are superseded by the `latent_dilate` 0 rerun
(`inpaint_sd15_dil0`, "Experiments 2–3 rerun" below) and kept for comparison.

| Run | Pairs | K | Wall | Per sample | Peak GPU mem | Failures | S3 |
|---|---|---|---|---|---|---|---|
| Exp 2 | 722 (all) | 2 | 94 min | 3.7 s | 3.1 GB | 0 | `outputs/exp2_inpaint_2d/inpaint_sd15/` |
| Exp 3 | 90 (30 per bin, seed 0) | 8 | 45 min | 3.6 s | 3.2 GB | 0 | `outputs/exp3_diversity/inpaint_sd15/` |

Exp 2 by bin. Fractions are of the whole image; differences are mean |a − b| over mask pixels
and both samples, in 0–255 sRGB units. "Generated" is the latent-cell region the model
regenerates (`mask_gen.png`).

| Bin (m) | Pairs | Mask % | Generated % | Median generated / mask | Generated > 50% of image | Inpaint vs render | Sample 0 vs 1 | Near-black fill % (render) |
|---|---|---|---|---|---|---|---|---|
| 0.00–0.25 | 270 | 5.9 | 22.5 | 4.3× | 3.7% | 27.7 | 28.4 | 1.2 (1.3) |
| 0.25–0.50 | 254 | 15.4 | 38.8 | 2.6× | 24.0% | 34.2 | 34.4 | 0.9 (1.3) |
| 0.50–1.00 | 198 | 18.5 | 44.2 | 2.4× | 34.3% | 36.5 | 36.0 | 0.8 (1.4) |

Validation:
- Outside `mask_disocc.png`, every sample equals the render bit-for-bit (722/722 pairs in
  Exp 2, 90/90 in Exp 3). One pair has an empty mask; its samples are the render.
- Samples differ inside the mask (sample 0 vs 1 above). Pixel differences are not a diversity
  metric; pairwise LPIPS is still to come (`eval/diversity.py`).
- Near-black fills inside the mask (max channel < 20) are no more common than in the render
  itself. The worst pairs are dark scenes with no low-alpha pixels. Before low-alpha pixels were
  regenerated, uncovered pixels (rendered black) were continued into the mask: 3.5–4.5% of mask
  pixels on 2 of 6 smoke-test pairs, 0% after the fix.
- Exp 3 samples 0–1 use Exp 2's seeds and match them up to GPU numerics that vary with the batch
  size (4 vs 2): mean 0.02/255, max 6/255 per pixel. Bit-exact GPU reproducibility of a rerun
  has not been checked.
- Panels (first 30 pairs per run, `panel.jpg`): render | mask (+ generated region) | raw decode |
  samples | GT.

Observations for the team:
- **Fragmented masks cost the model its context.** Max-pooling to 8×8 latent cells plus one cell
  of dilation makes the regenerated region a median 3× the mask; in a third of the 0.50–1.00 m
  pairs it covers over half the image. Outside the mask the render is pasted back, but the model
  only sees grey there, so it fills those masks without seeing the surrounding scene. On large
  scattered masks (e.g. foliage at 55% masked) the raw decode is a different scene and the kept
  pixels form a collage of it and the render; one such decode even contains a hallucinated
  watermark. Expect this to hurt the reference metrics most at large translation. Cheap
  variants to compare once metrics exist: `latent_dilate: 0`, or giving the model the render
  (not grey) outside the pixel mask while blending only in the mask cells.
- Out-of-frustum border strips (labels 2) are inpainted along with occlusions; scoring on
  `labels == 1` is possible without a rerun.

## Experiments 2–3 — scores (DL3DV v1, `latent_dilate` 1; superseded)

Superseded by "Experiments 2–3 rerun with `latent_dilate` 0" below; the scoring rule is the same.

Scored with `scripts/score_regions.py` under the region rule decided 2026-12-01
(`docs/conventions.md`, "Masked metrics"): LPIPS is the spatial map of the composite averaged in
the region; DISTS, SSIM, KID and the no-reference score use 128-px patches with >= 10% in the
region; `disocc` = labels 1+2, `occl` = label 1 (occlusion inside the source frustum). Inpainting
(SD-1.5, Step 2 above) is the mean over its samples. Differences are inpainting − SHARP on the
same pairs, with a 95% CI from resampling scenes (140) and the win rate (share of pairs where
inpainting is better). Files: `outputs/exp1_dl3dv/metrics_sharp.csv`,
`outputs/exp2_inpaint_2d/{metrics,kid,diversity}_inpaint2d_sd15.csv` and `paired_tables.md`,
`outputs/exp3_diversity/...` likewise.

Check: SHARP's full-view rows from the new scorer equal `outputs/exp1_dl3dv/metrics.csv` exactly
(722 pairs, max |diff| 0 for every metric).

**Experiment 2 (722 pairs, K=2): inpainting does not beat SHARP on any reference metric.**

| Region | Metric | 0.00–0.25 | 0.25–0.50 | 0.50–1.00 | All (win rate) |
|---|---|---|---|---|---|
| disocc | LPIPS-Alex, SHARP → inpaint | 0.143 → 0.209 | 0.319 → 0.362 | 0.372 → 0.405 | 0.268 → 0.317 |
| disocc | diff [95% CI] | +0.066 [+0.059, +0.073] | +0.044 [+0.034, +0.053] | +0.033 [+0.020, +0.044] | +0.049 [+0.042, +0.056] (21%) |
| disocc | DISTS diff | +0.027 | +0.018 | +0.014 | +0.020 [+0.017, +0.022] (14%) |
| occl | LPIPS-Alex, SHARP → inpaint | 0.093 → 0.186 | 0.231 → 0.316 | 0.299 → 0.374 | 0.199 → 0.284 |
| occl | diff [95% CI] | +0.093 [+0.085, +0.101] | +0.085 [+0.077, +0.093] | +0.075 [+0.066, +0.084] | +0.085 [+0.079, +0.091] (4%) |
| occl | DISTS diff | +0.040 | +0.028 | +0.023 | +0.029 [+0.027, +0.032] (4%) |
| full | LPIPS-Alex diff | | | | +0.020 [+0.017, +0.023] (8%) |

- The deficit shrinks with translation (disocc LPIPS +0.066 → +0.033, win rate 9% → 31%), the
  direction the proposal predicted, but there is no crossover within 1 m.
- It is largest on in-frustum occlusion (`occl`, win rate 3–7%). Those are the scattered interior
  masks where the generated latent region is a median 3× the mask and the model sees grey
  instead of the surrounding scene (Step 2 above); the border strips (label 2) fare better.
- KID × 1e3 (subset std ≈ 0.5–1.1), SHARP → inpaint: disocc 3.9 → 4.4, 11.4 → 10.3,
  15.7 → 13.1; occl 7.6 → 12.5, 13.6 → 16.8, 18.0 → 19.7. Inpainting is slightly closer to the
  GT patch distribution on disocc at 0.25–1 m, by about 1–2.5 subset std: suggestive only.

**Experiment 3 (90 pairs, 30 per bin, K=8).**

| Region | | 0.00–0.25 | 0.25–0.50 | 0.50–1.00 |
|---|---|---|---|---|
| disocc | SHARP / mean of 8 / best of 8 (LPIPS-Alex) | 0.154 / 0.216 / 0.185 | 0.312 / 0.345 / 0.311 | 0.389 / 0.428 / 0.391 |
| occl | SHARP / mean of 8 / best of 8 | 0.103 / 0.187 / 0.152 | 0.245 / 0.319 / 0.281 | 0.294 / 0.380 / 0.338 |
| disocc | pairwise LPIPS among samples / pixel variance | 0.181 / 0.0136 | 0.291 / 0.0162 | 0.355 / 0.0211 |
| occl | pairwise LPIPS / pixel variance | 0.134 / 0.0133 | 0.238 / 0.0178 | 0.289 / 0.0197 |

- Diversity grows with translation, as predicted.
- Best-of-8 only reaches SHARP on disocc at 0.25–1 m and stays worse on `occl`: by the
  proposal's test, the GT is not inside this model's sample distribution for in-frustum
  occlusions, so the deficit is sample quality (or missing context), not only ambiguity.

**No-reference score: neither candidate is valid here.** `scripts/select_nr_iqa.py` on 57
validation pairs (`outputs/eval_nr_iqa/`): the real fill scores above a blurred fill and above a
texture pasted from another scene in only 2% (MUSIQ) and 21% (CLIP-IQA) of pairs; both rate the
pasted foreign texture higher than the real fill on average. The rule picked CLIP-IQA and its
column is filled (`nr_iqa`), but it rewards foreign texture, so it is not evidence of plausibility
(it prefers inpainting in 87% of pairs). Options: larger crops with context, another score, or
dropping the no-reference column and relying on KID.

## Experiment 3b — context ablation (DL3DV v1, 90 pairs)

Question: is inpainting worse than SHARP (above) because the model loses its context around
fragmented masks? Same 90 pairs as Exp 3 (30 per bin) and the same seeds as Exp 3's samples 0–1
(checked: identical pair list, 0 seed mismatches), so every variant starts from the same noise.
K=2, scored with the rule above. Variants of `configs/inpaint/sd15_inpaint.yaml`:

- `sd15_dil0`: `latent_dilate: 0`, regenerating only the latent cells that contain masked pixels.
- `sd15_ctx`: `masked_image: pixels`, greying out only the generated pixels in the model's
  conditioning image instead of whole latent cells.
- `sd15_dil0_ctx`: both.

LPIPS-Alex in the region; differences with 95% scene-bootstrap CI and win rate.

| Region | Variant | vs baseline (sd15) | vs SHARP | 0–0.25 m vs SHARP | 0.25–0.5 m | 0.5–1 m |
|---|---|---|---|---|---|---|
| disocc | sd15 (baseline) | — | +0.045 [+0.029, +0.063] (22%) | +0.062 | +0.035 | +0.039 |
| disocc | sd15_ctx | −0.019 [−0.030, −0.007] (77%) | +0.026 [+0.008, +0.044] (39%) | | | |
| disocc | **sd15_dil0** | **−0.040 [−0.046, −0.034] (97%)** | **+0.005 [−0.009, +0.020] (41%)** | +0.024 | −0.002 | −0.006 |
| disocc | sd15_dil0_ctx | −0.040 [−0.047, −0.032] (89%) | +0.005 [−0.009, +0.020] (44%) | +0.015 | +0.000 | +0.001 |
| occl | sd15 (baseline) | — | +0.082 [+0.069, +0.094] (1%) | +0.087 | +0.075 | +0.085 |
| occl | sd15_ctx | +0.001 [−0.014, +0.016] (55%) | +0.083 [+0.069, +0.097] (3%) | | | |
| occl | **sd15_dil0** | **−0.040 [−0.049, −0.032] (90%)** | **+0.042 [+0.032, +0.051] (11%)** | +0.057 | +0.035 | +0.033 |
| occl | sd15_dil0_ctx | −0.029 [−0.040, −0.018] (78%) | +0.053 [+0.042, +0.063] (3%) | +0.054 | +0.050 | +0.055 |

DISTS agrees: on disocc, sd15_dil0 − baseline is −0.014 [−0.016, −0.012] (96%), and
sd15_dil0 − SHARP is +0.004 [−0.000, +0.007]; at 0.5–1 m it is −0.003 [−0.008, +0.002].

- **The dilation was the main cost.** Removing it (`latent_dilate: 0`) improves on the baseline
  in 97% of pairs and closes ~90% of the gap to SHARP on the whole mask. On disocc at 0.25–1 m,
  SHARP and inpainting are now level (CIs include 0); SHARP still wins at 0–0.25 m. On
  in-frustum occlusion the deficit halves (+0.082 → +0.042) but remains.
- **Showing the render around the generated pixels does not help.** `ctx` alone helps disocc a
  little and does nothing on occl, and adding it to `dil0` makes occl worse. Panels show why: with
  fragmented masks the conditioning image becomes a salt-and-pepper mix of grey and real pixels,
  and the model reproduces that speckle as a grey halftone texture in the fill (e.g. the
  greenhouse pair at 55% masked, 0.5–1 m). Reference metrics only partly catch this.
- On the same greenhouse pair, `dil0` fills a coherent greenhouse floor where the baseline
  invented a gravel floor and debris, though it also hallucinates people and a dog.
- 90 pairs and K=2; the variant–baseline differences are paired on identical noise, so they are
  tight, but the variant-vs-SHARP numbers carry the 90-pair uncertainty shown.

## Experiments 2–3 rerun with `latent_dilate` 0 (DL3DV v1)

After Exp 3b, `latent_dilate: 0` is the default: `exp2_inpaint_2d.yaml` and `exp3_diversity.yaml`
use `configs/inpaint/sd15_inpaint_dil0.yaml` (backbone `sd15_dil0`). Everything else is as in
Step 2 above. One g6.xlarge (L4), 2026-12-02. Scored with the rule above; no no-reference column,
because `metrics.yaml` has `nr_iqa: null` after both candidates failed validation. Files:
`outputs/<exp>/inpaint_sd15_dil0/`, `{metrics,kid,diversity,summary}_inpaint2d_sd15_dil0.*`,
`paired_vs_sharp_dil0.md` (both backbones − SHARP), `paired_dil0_vs_dil1.md` (dil 0 − dil 1),
`check_sd15_dil0.json`.

| Run | Pairs | K | Wall | Per sample | Peak GPU mem | Failures | S3 |
|---|---|---|---|---|---|---|---|
| Exp 2 | 722 (all) | 2 | 95 min | 3.8 s | 3.1 GB | 0 | `outputs/exp2_inpaint_2d/inpaint_sd15_dil0/` |
| Exp 3 | 90 (30 per bin, seed 0) | 8 | 45 min | 3.6 s | 3.2 GB | 0 | `outputs/exp3_diversity/inpaint_sd15_dil0/` |

Checks (`check_sd15_dil0.json`):
- Same pair lists as the dil 1 runs (722 and 90) and 0 seed mismatches, so each sample starts from
  the same noise as its dil 1 counterpart. Every pair records `latent_dilate` 0.
- Outside `mask_disocc.png`, every sample equals the render bit-for-bit (both runs).
- Exp 3 samples 0–1 match Exp 2's up to GPU numerics: mean 0.003/255, max 3/255 per pixel.
- Generated region / mask (median), dil 0 vs dil 1: 2.1× vs 4.3×, 1.6× vs 2.6×, 1.5× vs 2.4× per
  bin; pairs whose generated region covers > 50% of the image: 0% / 3.1% / 1.5% (was 3.7% /
  24.0% / 34.3%).
- Consistent with Exp 3b: on its 90 pairs, Exp 3's mean of 8 gives disocc LPIPS − SHARP
  +0.003 [−0.010, +0.017], vs +0.005 for Exp 3b's K=2.

**Experiment 2 (722 pairs, K=2): level with SHARP on the whole mask overall, better at 0.5–1 m;
still worse on in-frustum occlusion.** LPIPS-Alex in the region; 95% scene-bootstrap CI; win rate.

| Region | Metric | 0.00–0.25 | 0.25–0.50 | 0.50–1.00 | All (win rate) |
|---|---|---|---|---|---|
| disocc | LPIPS-Alex, SHARP → inpaint | 0.143 → 0.167 | 0.319 → 0.318 | 0.372 → 0.362 | 0.268 → 0.274 |
| disocc | diff [95% CI] | +0.025 [+0.018, +0.031] | −0.001 [−0.010, +0.007] | −0.010 [−0.020, −0.001] | +0.006 [−0.000, +0.012] (41%) |
| disocc | win rate | 23% | 50% | 56% | |
| disocc | DISTS diff | +0.012 | +0.003 | −0.001 [−0.005, +0.002] | +0.005 [+0.003, +0.007] (35%) |
| occl | LPIPS-Alex, SHARP → inpaint | 0.093 → 0.146 | 0.231 → 0.271 | 0.299 → 0.325 | 0.199 → 0.240 |
| occl | diff [95% CI] | +0.053 [+0.047, +0.059] | +0.040 [+0.034, +0.046] | +0.026 [+0.019, +0.033] | +0.041 [+0.036, +0.045] (13%) |
| occl | DISTS diff | +0.025 | +0.013 | +0.008 | +0.014 [+0.012, +0.016] (16%) |
| full | LPIPS-Alex diff | +0.007 | +0.006 | +0.005 | +0.006 [+0.004, +0.008] (25%) |
| full | DISTS diff | +0.001 | −0.002 | −0.005 [−0.007, −0.002] | −0.001 [−0.003, −0.000] (49%) |

dil 0 − dil 1 on the same pairs and noise: disocc LPIPS −0.043 [−0.045, −0.041] (better in 99%
of pairs), occl −0.044 [−0.047, −0.041] (94%), DISTS −0.015 on both, and the same in every bin.

- **The trend now crosses.** The disocc deficit goes +0.025 → −0.001 → −0.010 with translation:
  SHARP wins at 0–0.25 m, they are level at 0.25–0.5 m, and inpainting is slightly better at
  0.5–1 m (CI just excludes 0, win rate 56%; DISTS level). This is the direction the proposal
  predicted, but the effect at 0.5–1 m is small.
- **In-frustum occlusion is still a deficit** (+0.041 overall, win rate 6–21% per bin), about
  half the dil 1 gap (+0.085), shrinking with translation.
- PSNR in the region is ~2 dB lower than SHARP's (−2.0 [−2.2, −1.8]), as expected of a sample
  rather than a regression to the mean.
- KID × 1e3 (subset std ≈ 0.4–1.1), SHARP → inpaint: disocc 3.9 → 3.0, 11.4 → 7.7, 15.7 → 10.2;
  occl 7.6 → 9.4, 13.6 → 13.1, 18.0 → 16.0. On disocc the inpainted patches are closer to the GT
  patch distribution than SHARP's in every bin, by ~2 subset std at 0–0.25 m and 4–7 at 0.25–1 m; on occl only at
  0.5–1 m (≈ 2 std), and worse at 0–0.25 m.

**Experiment 3 (90 pairs, 30 per bin, K=8).**

| Region | | 0.00–0.25 | 0.25–0.50 | 0.50–1.00 |
|---|---|---|---|---|
| disocc | SHARP / mean of 8 / best of 8 (LPIPS-Alex) | 0.154 / 0.176 / 0.148 | 0.312 / 0.307 / 0.279 | 0.389 / 0.382 / 0.355 |
| occl | SHARP / mean of 8 / best of 8 | 0.103 / 0.157 / 0.134 | 0.245 / 0.278 / 0.250 | 0.294 / 0.326 / 0.297 |
| disocc | pairwise LPIPS among samples / pixel variance | 0.140 / 0.0083 | 0.237 / 0.0108 | 0.300 / 0.0144 |
| occl | pairwise LPIPS / pixel variance | 0.092 / 0.0071 | 0.174 / 0.0100 | 0.223 / 0.0113 |

- Best of 8 now beats SHARP on disocc in every bin, and comes within 0.005 of it on occl at 0.25–1 m
  (0.250 vs 0.245, 0.297 vs 0.294). At 0–0.25 m on occl, the GT is still outside the
  sample distribution by this test.
- Diversity still grows with translation, but is 15–23% (disocc) and 23–31% (occl) lower than
  with dil 1 (pairwise LPIPS 0.181 / 0.291 / 0.355 on disocc). With less regenerated area the
  samples are more constrained by the kept context. Mean-of-8 vs SHARP on disocc:
  +0.022, −0.005, −0.007 (CIs include 0 at 0.25–1 m).

## Condition 3 — propagation into 3D on pairs (DL3DV v1)

Run 2026-12-02 on g6.xlarge (L4): `scripts/run_color_opt.py` with `configs/exp/exp4_color_opt.yaml`
(25 steps, lr 0.01, λ = 3), from the `latent_dilate` 0 Exp 2 fills. 722 pairs, 140 sources,
47 min, 0 failures. Outputs: `s3://sharp-repair-559169202307/outputs/exp4_color_opt/`
(`metrics_colopt3d.csv`, `folds.csv`, `paired_vs_sharp.md`, 30 panels).

Every pair is scored **held out**: per source, targets sorted by translation are dealt into folds
of 2 (rank r → fold r mod n_folds, so folds mix bins); for each fold, colors are optimized on the
other targets' inpainted views (≤ 4, inside their masks; sample k for optimization k, K = 2) plus
the source anchor, and the fold's targets are rendered. `anchor_only` is the same optimization
without fill views.

LPIPS-Alex, condition − SHARP on the same pairs (95% scene-bootstrap CI, win rate):

| Region | Condition | 0.00–0.25 | 0.25–0.50 | 0.50–1.00 | All (win rate) |
|---|---|---|---|---|---|
| disocc | C2: 2D fill of the view itself | +0.025 | −0.001 | −0.010 | +0.006 [−0.000, +0.012] (41%) |
| disocc | anchor only | +0.008 | +0.009 | +0.010 | +0.009 [+0.007, +0.011] (16%) |
| disocc | C3: propagated, held out | +0.022 | +0.025 | +0.026 | +0.024 [+0.020, +0.028] (14%) |
| occl | C2 | +0.053 | +0.040 | +0.026 | +0.041 [+0.036, +0.045] (13%) |
| occl | anchor only | +0.006 | +0.012 | +0.012 | +0.010 [+0.008, +0.012] (18%) |
| occl | C3 | +0.026 | +0.035 | +0.035 | +0.032 [+0.028, +0.035] (8%) |
| full | anchor only | −0.011 | −0.007 | −0.005 | −0.008 [−0.010, −0.006] (81%) |
| full | C3 | −0.002 | +0.002 | +0.003 | |

DISTS agrees in sign on every masked row (disocc C3 +0.012, anchor only +0.006).

- **Propagated fills hurt views they were not fitted to.** C3 − anchor only on disocc is
  +0.015 [+0.012, +0.018] (better in 23% of pairs), flat across bins: the same cost as our fill
  vs the floor in Experiment 4 (+0.015). Two independent protocols agree.
- C2 and C3 answer different questions: C2 fills the scored view itself; C3 never sees it. That
  C3 is less bad than C2 on occl (+0.032 vs +0.041) may come from averaging up to 4 views' colors
  per Gaussian, which pulls toward a mean like SHARP's; this is a hypothesis, not tested.
- The anchor improves the full view (−0.008, 81%: observed content fits the source photo better)
  but slightly hurts the masks (+0.009), as in Experiment 4.

## Experiment 4 — triplets: does the repair survive in 3D? (DL3DV v1)

Run 2026-12-02 on g6.xlarge (L4): `scripts/run_exp4.py` with `configs/exp/exp4_color_opt.yaml`
(25 Adam steps, lr 0.01, anchor weight λ = 3, from Bo's oracle tuning), triplets from
`outputs/exp4_triplets/selection/` with `per_v3: best` (467 triplets, 338 distinct V2, 123
scenes). 52 min, 0 failures. Outputs: `s3://sharp-repair-559169202307/outputs/exp4_triplets/color_opt/`
(`metrics.csv`, `fit.csv`, `tables.md` from `scripts/exp4_tables.py`, 30 panels: GT | sharp |
floor | Telea | ours | oracle).

Conditions differ only in the fill of V2's mask before the same color optimization (V2's fill
inside its mask + the V1 photo as anchor); all are rendered and scored at the held-out V3 with
the region rule above:
- `floor`: no fill (anchor term only). The baseline, so the anchor's own effect cancels.
- `telea`: OpenCV Telea inpainting of the SHARP render.
- `ours`: SD-1.5 with `latent_dilate` 0 (Exp 2's samples; one optimization per sample, mean of 2).
- `oracle`: the real V2 photo after a per-channel affine color match to the render outside the
  mask (`optimize/fills.py`), the ceiling for color-only repair.
- `sharp`: SHARP's Gaussians untouched (reference only).

LPIPS-Alex at V3, condition − floor, 95% scene-bootstrap CI, win rate; gap closed =
(floor − cond) / (floor − oracle):

| Region | Condition | 0.00–0.25 | 0.25–0.50 | 0.50–1.00 | All (win rate) | Gap closed [95% CI] |
|---|---|---|---|---|---|---|
| disocc | oracle | −0.023 | −0.057 | −0.064 | −0.047 [−0.053, −0.040] (87%) | 100% |
| disocc | ours | +0.015 | +0.017 | +0.014 | +0.015 [+0.012, +0.019] (22%) | −33% [−43%, −24%] |
| disocc | Telea | +0.029 | +0.044 | +0.044 | +0.039 [+0.034, +0.043] (6%) | −83% [−94%, −73%] |
| occl | oracle | −0.009 | −0.037 | −0.047 | −0.030 [−0.035, −0.025] (81%) | 100% |
| occl | ours | +0.015 | +0.019 | +0.024 | +0.019 [+0.017, +0.022] (15%) | −65% [−81%, −52%] |
| occl | Telea | +0.012 | +0.021 | +0.035 | +0.022 [+0.017, +0.027] (20%) | −74% [−90%, −59%] |

Floor LPIPS at V3: disocc 0.142 / 0.297 / 0.377, occl 0.099 / 0.219 / 0.307. DISTS and PSNR
agree in sign for every row (e.g. disocc DISTS: oracle −0.013, ours +0.007, Telea +0.013).

- **Color-only propagation works when the fill is right.** With the real V2 pixels, the held-out
  V3 improves in 87% of triplets, more at larger translation (−0.023 → −0.064). The protocol can
  detect a good repair.
- **Our fills do not transfer.** Propagated into the Gaussians, they make V3 worse than no fill
  (gap closed −33% on the whole mask, −65% on occlusion), though less than Telea on the whole
  mask. The deficit is flat across bins on disocc, so the gap closed improves with translation
  (−63% → −30% → −23%) only because the oracle's gain grows.
- Why, in part: at V2 itself, optimizing toward our fill lowers in-mask PSNR (floor 16.50 →
  ours 15.84 dB; oracle 22.11 dB). A sample that is level with SHARP in LPIPS at V2 (Exp 2) is
  still a different scene there, and its colors land on Gaussians that V3 sees from another angle.
- The anchor term alone slightly hurts V3 (untouched SHARP − floor: −0.009 disocc, 83%) while
  fitting V1 to 46 dB (untouched 34.8 dB): 25 steps at λ = 3 overfit the source photo's colors
  onto Gaussians that V3 sees. This is why fills are compared with the floor, not with SHARP.
- Not run yet: the second-view condition (deferred), multiple samples or views per V2.

## Second backbone: SD-2 (Experiments 2–4); SDXL tried and dropped (DL3DV v1)

The midway plan has one row per backbone. The second backbone runs under the same protocol as
`sd15_dil0`: the same loop, DDIM 50 from pure noise in the mask (strength 1.0), empty prompt,
guidance 1.0, `latent_dilate` 0, `masked_image: cells`, the same pairs and seeds. One g6.xlarge
(L4), 2026-12-07. Jobs: `scripts/aws/backbone_jobs.sh <stage> <backbone>`.

**SDXL-inpaint 0.1 first, dropped after a smoke test.** `diffusers/stable-diffusion-xl-1.0-inpainting-0.1`
(2.6B UNet; `configs/inpaint/sdxl_inpaint.yaml`, loader support with tests in `load_backbone`) on
12 pairs (4 per bin, K=2) was worse than SD-1.5 on every pair: in-mask LPIPS-Alex 0.390 vs 0.297
(SHARP 0.298) on disocc, and DISTS 0.185 vs 0.147. Fills are blocky along latent cells and washed
out, sometimes with invented text. It is the model in this regime, not our loop. On the same 12 pairs
and generated region (`scripts/diag_sdxl_pipeline.py`, `diag_sdxl_native.py`; LPIPS spatial map
averaged in the mask, sample 0):

| Fill | LPIPS in mask | vs SD-1.5 |
|---|---|---|
| SD-1.5 (`sd15_dil0`) | 0.318 | |
| SDXL, our loop, 960×576 | 0.412 | worse on 12/12 |
| SDXL, diffusers' `StableDiffusionXLInpaintPipeline`, strength 1.0 | 0.490 | worse on 12/12 (and worse than our loop on 12/12) |
| SDXL, diffusers' pipeline, strength 0.99 (model-card setting) | 0.399 | worse on 12/12 |
| SDXL, our loop at native 1344×768 (upsampled ×1.4, decoded back) | 0.401 | worse on 12/12 |

The model card warns of quality loss at strength 1.0, and neither the model-card strength nor a native
size closes the gap. Speed was not the issue (11.8 s/pair at K=2, 11.5 GB). Outputs:
`s3://…/outputs/smoke/sdxl_2026-12-07/`.

**SD-2 inpainting instead.** `sd2-community/stable-diffusion-2-inpainting` (community mirror of
stabilityai's `512-inpainting-ema`; the original repo is gone), pinned to `5f74973c`
(`configs/inpaint/sd2_inpaint.yaml`, backbone `sd2`). It needed no code changes. Its smoke test was level
with SD-1.5, and the fills look clean.

| Run | Pairs | K | Wall | Per pair | Peak GPU mem | Failures | S3 |
|---|---|---|---|---|---|---|---|
| Exp 2 | 722 | 2 | 85 min | 6.7 s | 3.1 GB | 0 | `outputs/exp2_inpaint_2d/inpaint_sd2/` |
| Exp 3 | 90 (same subset) | 8 | 40 min | 25.4 s | 3.2 GB | 0 | `outputs/exp3_diversity/inpaint_sd2/` |

Checks (`check_sd2.json`, `scripts/check_sd2.py`):
- Same pair lists as `sd15_dil0` (722 and 90), 0 seed mismatches.
- Every sample equals the render bit-for-bit outside `mask_disocc.png`.
- Exp 3 samples 0–1 match Exp 2's (mean 0.003/255, max 4/255).
- The generated region / mask is identical to `sd15_dil0`'s (2.08× / 1.57× / 1.54×), since it
  depends only on the mask.

Files: `{metrics,kid,diversity,summary}_inpaint2d_sd2.*`, `paired_vs_sharp_sd2.md` (both backbones
− SHARP), `paired_sd2_vs_sd15_dil0.md` (sd2 − sd15_dil0, same pairs and seeds).

**Experiment 2 (722 pairs, K=2): SD-2 reproduces SD-1.5's pattern, slightly worse throughout.**
LPIPS-Alex in the region; 95% scene-bootstrap CI; win rate.

| Region | Comparison | 0.00–0.25 | 0.25–0.50 | 0.50–1.00 | All (win rate) |
|---|---|---|---|---|---|
| disocc | SD-1.5 − SHARP | +0.025 | −0.001 [−0.010, +0.007] | −0.010 [−0.020, −0.001] | +0.006 [−0.000, +0.012] (41%) |
| disocc | SD-2 − SHARP | +0.032 [+0.026, +0.039] | +0.007 [−0.001, +0.016] | −0.002 [−0.012, +0.008] | +0.014 [+0.008, +0.020] (37%) |
| disocc | SD-2 − SD-1.5 | +0.007 | +0.008 | +0.009 | +0.008 [+0.007, +0.010] (30%) |
| occl | SD-1.5 − SHARP | +0.053 | +0.040 | +0.026 | +0.041 [+0.036, +0.045] (13%) |
| occl | SD-2 − SHARP | +0.054 | +0.042 | +0.029 | +0.043 [+0.038, +0.048] (12%) |
| occl | SD-2 − SD-1.5 | +0.001 | +0.002 | +0.003 | +0.002 [+0.001, +0.003] (40%) |
| full | SD-2 − SHARP | +0.008 | +0.008 | +0.007 | +0.008 [+0.006, +0.009] (22%) |

- **The trend replicates.** On disocc the deficit shrinks with translation for both backbones
  (SD-2: +0.032 → +0.007 → −0.002). SD-2 reaches parity at 0.5–1 m but does not clearly cross
  (CI includes 0).
- **SD-2 is a little worse than SD-1.5 everywhere**: +0.008 LPIPS on disocc (better in 30% of
  pairs), flat across bins. DISTS agrees (+0.002 [+0.001, +0.002]). On occl the two are nearly
  tied (+0.002).
- DISTS vs SHARP, disocc: +0.006 [+0.004, +0.008] overall (SD-1.5 +0.005). PSNR in the region:
  −2.2 dB (SD-1.5 −2.0).
- KID × 1e3 (subset std ≈ 0.5–1.1), SHARP / SD-1.5 / SD-2: disocc 3.9 / 3.0 / 3.2, 11.4 / 7.7 /
  8.3, 15.7 / 10.2 / 11.1; occl 7.6 / 9.4 / 9.4, 13.6 / 13.1 / 13.7, 18.0 / 15.9 / 16.7. On
  disocc both backbones' patches are closer to the GT distribution than SHARP's at 0.25–1 m
  (SD-2 by ~4–5 subset std).

**Experiment 3 (90 pairs, K=8).**

| Region | Backbone | SHARP / mean of 8 / best of 8, 0.00–0.25 | 0.25–0.50 | 0.50–1.00 | Diversity (pairwise LPIPS) |
|---|---|---|---|---|---|
| disocc | SD-1.5 | 0.154 / 0.176 / 0.148 | 0.312 / 0.307 / 0.279 | 0.389 / 0.382 / 0.355 | 0.140 / 0.237 / 0.300 |
| disocc | SD-2 | 0.154 / 0.185 / 0.152 | 0.312 / 0.311 / 0.283 | 0.389 / 0.390 / 0.358 | 0.148 / 0.241 / 0.310 |
| occl | SD-1.5 | 0.103 / 0.157 / 0.134 | 0.245 / 0.278 / 0.250 | 0.294 / 0.326 / 0.297 | 0.092 / 0.174 / 0.223 |
| occl | SD-2 | 0.103 / 0.157 / 0.138 | 0.245 / 0.281 / 0.256 | 0.294 / 0.333 / 0.302 | 0.090 / 0.177 / 0.231 |

- With SD-2 too, best of 8 beats SHARP on disocc in every bin (barely at 0–0.25 m: 0.152 vs
  0.154), and diversity grows with translation. Both Exp 3 findings hold for two backbones.
- Mean of 8, SD-2 − SD-1.5, on disocc: +0.007 [+0.005, +0.010] (better in 27%), the same gap as in
  Exp 2.

**Experiment 4 with SD-2 fills (467 triplets).** `run_exp4.py --inpaint-dir
outputs/exp2_inpaint_2d/inpaint_sd2 --conditions floor,ours,oracle`, otherwise as above. 36 min,
0 failures. Outputs: `outputs/exp4_triplets/color_opt_sd2/` (`metrics.csv`, `fit.csv`, `tables.md`,
panels). Floor and oracle were rerun as a control and reproduce the original run: max |ΔLPIPS| 7e-5
per triplet.

| Region | Fill | 0.00–0.25 | 0.25–0.50 | 0.50–1.00 | All (win rate) | Gap closed [95% CI] |
|---|---|---|---|---|---|---|
| disocc | oracle | −0.023 | −0.057 | −0.064 | −0.047 [−0.053, −0.040] (87%) | 100% |
| disocc | ours, SD-1.5 | +0.015 | +0.017 | +0.014 | +0.015 [+0.012, +0.019] (22%) | −33% [−43%, −24%] |
| disocc | ours, SD-2 | +0.018 | +0.022 | +0.020 | +0.020 [+0.017, +0.023] (20%) | −43% [−54%, −33%] |
| occl | ours, SD-1.5 | +0.015 | +0.019 | +0.024 | +0.019 [+0.017, +0.022] (15%) | −65% [−81%, −52%] |
| occl | ours, SD-2 | +0.017 | +0.020 | +0.026 | +0.021 [+0.018, +0.023] (14%) | −69% [−86%, −56%] |

- **The 3D result replicates with a second backbone.** Propagated SD-2 fills also make the held-out
  V3 worse than no fill, in every bin and both regions.
- SD-2 − SD-1.5 fills at V3, paired on the triplets: disocc +0.005 [+0.003, +0.006] (SD-2 better in
  31%), occl +0.001 [+0.000, +0.002]. That is the same ordering as in 2D, at about half the size
  (Exp 2: +0.008).
- At V2, optimizing toward SD-2's fill gives in-mask PSNR 15.70 dB (SD-1.5 15.84, floor 16.50,
  oracle 22.11). The fills themselves score 14.87 dB against the real V2 (SD-1.5 15.03).

**Summary.** Two backbones give the same picture in 2D (parity with SHARP on disocc at large
translation, a deficit on occlusion, best of 8 beating SHARP, diversity rising with translation) and
in 3D (independent fills do not transfer). The older, smaller SD-1.5 is marginally the best of the
three we tried. The larger SDXL-inpaint is clearly worse at strength 1.0 in this setting. A bigger
backbone is not what limits us; view consistency of the fills is.

- Not run: the Exp 4 second-view condition (still deferred), Telea (it does not depend on the
  backbone; see the Exp 4 table above), and SDXL beyond the smoke test.

## Experiment 4, second-view condition: how much is geometry? (DL3DV v1)

The midway plan's last Exp 4 row: SHARP on the real V2 photo, scale-aligned and swapped into V2's
mask, so geometry is corrected as well as color (`optimize/second_view.py`, `run_exp4.py
--conditions floor,oracle,second_view,second_view_raw`). Per V2 view:
1. Run SHARP on the V2 photo (its focal length from the manifest).
2. Scale it by `s = median(V1 depth at V2 / V2-SHARP depth)`, over pixels both cover (alpha > 0.5)
   outside V2's mask.
3. Map it into V1's frame with `[s R^T | -R^T t]`.
4. Drop the V1 Gaussians that carry 90% of the alpha in V2's mask (the triplet-selection tags), and
   add the V2 Gaussians that carry 90% of V2's own render in that mask.
5. Run the oracle's Step 3: the real V2 pixels, color-matched, in the mask, plus the V1 anchor (25
   steps, λ = 3).

So second view − oracle isolates geometry. Two variants:
- `second_view` (headline) also drops added Gaussians whose centres lie > 10% in front of V1's
  rendered depth on pixels V1 covers.
- `second_view_raw` skips that filter. In the smoke test, the unfiltered swap cost 2–4 dB of V1
  PSNR before Step 3; dropping V1's tagged Gaussians alone cost < 0.3 dB.

One g6.xlarge (L4), 2026-12-08: 467 triplets, 338 V2 views, 71 min, 0 failures. Outputs:
`outputs/exp4_triplets/color_opt_second_view/` (`metrics.csv`, `fit.csv`, `tables.md`,
`tables_geometry.csv`, `panels/` GT | floor | oracle | second_view | second_view_raw, `panels_v2/`
V1 render | swap before Step 3 | photo). Floor and oracle reproduce the original run (max
|ΔLPIPS| 7e-5 per triplet).

Checks:
- Unit tests (`tests/test_second_view.py`): the scale recovers a known ratio, the similarity
  inverts pose and scale, covariances map as `L Σ Lᵀ` through SHARP's `apply_transform`, and the
  swap and the filter behave as specified.
- Swap, per V2 (median [p10, p90]): scale 1.003 [0.93, 1.08], with per-pixel ratio IQR 6%
  [3%, 15%]. So V2's SHARP depth agrees with V1's scene up to a few percent, without any fitting
  beyond one scalar. It drops 15k [8k, 25k] V1 Gaussians and adds 105k [34k, 196k], of which the
  filter removes 4.3k [0.8k, 15k].
- Before Step 3, in-mask PSNR at V2 is 22.8 dB (filtered) / 25.1 dB (raw); floor 16.5 dB. V1 PSNR
  is 34.2 / 31.5 dB (the untouched SHARP render at V1: ~35 dB). After Step 3: V2 in-mask 27.3 /
  28.6 dB (oracle 22.1), V1 40.4 / 36.8 dB (oracle 41.3).

LPIPS-Alex at V3, condition − floor, 95% scene-bootstrap CI, win rate; gap closed relative to the
oracle (> 100% = beyond the color-only ceiling):

| Region | Condition | 0.00–0.25 | 0.25–0.50 | 0.50–1.00 | All (win rate) | Gap closed |
|---|---|---|---|---|---|---|
| disocc | oracle (color only) | −0.023 | −0.057 | −0.064 | −0.047 [−0.053, −0.040] (87%) | 100% |
| disocc | second view | −0.044 | −0.123 | −0.139 | −0.099 [−0.112, −0.087] (88%) | 213% [194%, 234%] |
| disocc | second view, raw | −0.042 | −0.123 | −0.145 | −0.100 [−0.113, −0.088] (87%) | 215% |
| occl | oracle | −0.009 | −0.037 | −0.047 | −0.030 [−0.035, −0.025] (81%) | 100% |
| occl | second view | −0.012 | −0.059 | −0.082 | −0.049 [−0.056, −0.041] (81%) | 163% [145%, 185%] |
| occl | second view, raw | −0.006 | −0.058 | −0.092 | −0.049 [−0.057, −0.041] (77%) | 165% |
| full | oracle | +0.001 | −0.005 | −0.011 | −0.005 [−0.006, −0.003] (70%) | 100% |
| full | second view | +0.000 | −0.016 | −0.029 | −0.014 [−0.017, −0.011] (74%) | 296% |
| full | second view, raw | +0.006 | −0.013 | −0.028 | −0.011 [−0.014, −0.007] (66%) | 225% |

Geometry alone, second view − oracle on the same triplets (`tables_geometry.csv`): disocc −0.020 /
−0.066 / −0.076 by bin, −0.052 [−0.062, −0.044] overall, better in 88% of triplets. occl −0.019
[−0.025, −0.014] (70%), full −0.009 [−0.011, −0.007] (74%). DISTS and PSNR agree in sign for every
"all" row (disocc DISTS −0.013 [−0.016, −0.011], PSNR +0.56 dB [+0.40, +0.73]).

- **Geometry is half of what can be gained at held-out views.** On disocc, the floor-to-second-view
  improvement (−0.099) splits into appearance (floor → oracle, −0.047, 47%) and geometry (oracle →
  second view, −0.052, 53%). The split is the same in every bin: 53/47 at 0–0.25 m, 46/54 at
  0.25–1 m. Color-only repair, even with perfect pixels, can reach at most about half of it.
- **Geometry matters more as the camera moves.** The geometry gain grows with translation (−0.020 →
  −0.066 → −0.076), as does the appearance gain.
- **Our fills against the full ceiling.** SD-1.5 fills (+0.015 vs floor) close −16% of the floor →
  second-view gap (−33% of the color-only gap): −33% / −14% / −10% by bin.
- **The filter matters off the mask, not in it.** Filtered and raw are equal on disocc. The raw swap
  is worse on the full view at 0–0.25 m (+0.006 vs floor, where filtered is +0.000; occl +0.004 vs
  the oracle) and leaves V1 3.6 dB lower after Step 3. Added Gaussians in front of observed
  surfaces cost the content V1 and V3 share, while the gain at large translation is the same.
- **Caveat.** This condition uses a real second photograph, so it is a ceiling (like the oracle), not
  a single-image method. It says what fixing geometry would be worth, not how to fix it from one
  image. The tagged-set swap also inherits SHARP-on-V2's own errors (one global scale; per-pixel
  ratio IQR 6%, up to 15%).
