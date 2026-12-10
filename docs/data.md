# Data

S3 layout: `s3://<bucket>/{raw,processed,manifests,outputs,checkpoints}/`.

## Tanks and Temples (replication)

Source: `nerfbaselines/nerfbaselines-data` (`tanksandtemples/`) + official poses and alignment files.
S3: `raw/tnt/nerfbaselines/<scene>[_2down].tar.gz`, `raw/tnt/official/<scene>/{<Scene>_COLMAP_SfM.log, <Scene>_trans.txt}`.

- Images: `<scene>/images/` (full resolution, undistorted PINHOLE; `images_2/` is ×2-downscaled).
  COLMAP `sparse/cameras.bin` K is for full resolution; the loader rescales K to the image it loads.
- Metric scale: Sim(3) Umeyama fit from nerfbaselines camera centres to the official SfM centres
  mapped through `<Scene>_trans.txt` (SfM → LiDAR, meters). The official `.log` lists cameras in
  image order (entry k ↔ `(k+1):06d.jpg`). Cameras are then expressed in the LiDAR frame.
  The fit is iteratively trimmed (`scale_align.robust_sim3`: drop residuals above
  max(5 cm, 5 × median), refit, repeat). On Church and Courthouse, contiguous stretches of the
  nerfbaselines COLMAP rerun disagree with the official poses by metres (plain least squares gave
  2.33 m and 7.51 m RMSE and a ~3% scale bias); those frames are dropped from the scene, and the
  list is in `tnt.jsonl.stats.json` (`dropped_frames`). Frames with no official pose are dropped too.
- Check: warping source pixels into the target with metric COLMAP depth lands within 0.32 px
  (median) on Ignatius, so poses and K are consistent.
- Pairs: consecutive 10-view sets; ordered pairs whose overlap is > 0.6 in both directions;
  min(512, #pairs) sampled uniformly (seed 0) over the dataset. Overlap is approximated by
  reprojecting each frame's observed COLMAP points into the other frame (no occlusion test),
  instead of the paper's LiDAR depth overlap.
- `python scripts/data/build_manifest.py --data configs/data/tnt.yaml --data-root ~/data/tnt --out manifests/tnt.jsonl`
  (also writes `manifests/tnt.jsonl.stats.json`).

| Scene | Frames used | Official poses | Dropped | Scale (→ m) | Sim(3) RMSE (inliers) | Candidate pairs | Pairs | Pairs per bin (0–0.25 / 0.25–0.5 / 0.5–1 / >1 m) |
|---|---|---|---|---|---|---|---|---|
| Barn | 410 | 410 | 0 | 4.1306 | 1.2 cm | 2878 | 74 | 1 / 6 / 20 / 47 |
| Caterpillar | 383 | 383 | 0 | 1.5670 | 5.8 mm | 2832 | 47 | 5 / 7 / 11 / 24 |
| Church | 469 | 644 | 38 | 3.5523 | 1.4 cm | 3202 | 62 | 11 / 4 / 12 / 35 |
| Courthouse | 986 | 1106 | 120 | 9.5206 | 4.1 cm | 7464 | 178 | 12 / 14 / 42 / 110 |
| Ignatius | 263 | 263 | 0 | 0.8832 | 2.4 mm | 1650 | 37 | 4 / 8 / 12 / 13 |
| Meetingroom | 371 | 371 | 0 | 1.4725 | 2.8 mm | 2442 | 59 | 3 / 11 / 20 / 25 |
| Truck | 251 | 251 | 0 | 1.2804 | 3.0 mm | 1880 | 55 | 1 / 16 / 12 / 26 |
| **Total** | 3133 | | 158 | | | 22348 | 512 | 37 / 66 / 129 / 280 |

Official files fetched 2026-11-18 (Drive copy, since `gdown` on the originals is rate-limited) and
stored in S3. Church's nerfbaselines set has 507 images numbered up to `000600`; the official log
has 644 entries. The 512 pairs are sampled uniformly over all scenes' candidate pairs, as in the paper.
The earlier Ignatius-only manifest is kept as `manifests/tnt_ignatius_only.jsonl`.

## DL3DV-140 (main benchmark)

Source: `DL3DV/DL3DV-Benchmark`, 960P. S3: `raw/dl3dv/<hash>/{gaussian_splat/{images_4,sparse/0},nerfstudio/transforms.json}`
(141 scenes). Undistorted frames used by any pair: `processed/dl3dv/<hash>/gaussian_splat/images_4_undist/`.

**Images and intrinsics.** `images_4` is the *distorted* 3840×2160 capture (OPENCV, |k1| up to
0.065) downsampled ×4, while `sparse/0/cameras.bin` is the PINHOLE model of a COLMAP-undistorted
3828×2141 crop that is not in the download. Patch NCC of shared COLMAP points across views confirms
it (3 frame pairs: 0.75 treating `images_4` as that PINHOLE model, 0.81 as distorted, 0.84 after our
undistortion). So K and distortion come from `nerfstudio/transforms.json`, and frames are resampled
onto the pinhole camera with the same K (`dl3dv.undistort_frames`): principal point exactly at the
image centre, as SHARP assumes. **Use `images_4_undist`, not `images_4`, for anything pixel-aligned**
(GT targets, masks, inpainting). The principal-point flags in `manifests/dl3dv_scene_stats.csv`
came from the cropped model and no longer apply; one scene (`ec1e44d4dc`) has fx/fy differing by
1.03%, just over SHARP's 1% check, and is kept (SHARP uses fx). One scene (`07d9f9724c`) is 480×270.

**Metric scale.** s = median(SHARP depth / COLMAP depth) over the source frame's sparse points
where SHARP's rendered alpha > 0.5 (`run_sharp.py scale` → `manifests/dl3dv_scales.csv`).
All 141 scenes: 463–3,529 points (median 1,651); s from 0.089 to 3.02 (median 0.68); SHARP
median depth 0.30 m (close-up of leaves) to 21.8 m (a plaza). Translations are in metres at
SHARP's own depth scale, so unlike T&T, SHARP's depth error does not enter the pose here.

**Pairs (Condition 1 protocol, agreed 2026-11-18).**
- Source: the middle registered frame of each scene (index N // 2 by name).
- Targets: for each bin (0–0.25, 0.25–0.5, 0.5–1 m), the 2 frames with the highest COLMAP
  co-visibility with the source (fraction of the target's sparse points the source also sees),
  ties broken by sequence distance. Both directions along the walk are allowed (~50% each).
  → `manifests/dl3dv.jsonl`: 834 candidates (7 scenes move > 0.25 m per frame, so their first
  bin has 0–1 targets).
- Coverage filter (`scripts/data/freeze_dl3dv.py`): coverage = fraction of the *whole* target
  with alpha > 0.5 (the runbook's first-pass definition, not in-frustum only). Targets below 0.9
  are dropped and the scene's translation is capped there.
  → **`manifests/dl3dv_v1.jsonl` (frozen, 722 pairs, 140 scenes).** Versioned, never edited.
- Per-scene sources and targets, with drops struck through: [`docs/dl3dv_v1_selection.md`](dl3dv_v1_selection.md)
  (machine-readable: `manifests/dl3dv_v1_selection.csv`).

| Bin (m) | Candidates | Kept | Scenes | Dropped: coverage / cap | Mean coverage (kept) |
|---|---|---|---|---|---|
| 0.00–0.25 | 270 | 270 | 136 | 0 / 0 | 1.000 |
| 0.25–0.50 | 282 | 254 | 131 | 23 / 5 | 0.990 |
| 0.50–1.00 | 282 | 198 | 105 | 64 / 20 | 0.983 |

Scene `a726c1112a` has no pairs in v1: no frame within 0.25 m, and its first 0.25–0.5 m target
fails coverage, so the cap removes the rest.

Rebuild (needs a GPU for the first and third steps):

```bash
python scripts/run_sharp.py scale --data-root ~/data/dl3dv --out manifests/dl3dv_scales.csv
python scripts/data/build_manifest.py --data configs/data/dl3dv.yaml --data-root ~/data/dl3dv \
  --scales manifests/dl3dv_scales.csv --out manifests/dl3dv.jsonl
python scripts/run_sharp.py pairs --manifest manifests/dl3dv.jsonl --data-root ~/data/dl3dv \
  --out outputs/exp1_dl3dv/sharp
python scripts/data/freeze_dl3dv.py --manifest manifests/dl3dv.jsonl \
  --renders outputs/exp1_dl3dv/sharp --out manifests/dl3dv_v1.jsonl
python scripts/data/selection_doc.py manifests/dl3dv_v1_selection.csv --out docs/dl3dv_v1_selection.md
```
