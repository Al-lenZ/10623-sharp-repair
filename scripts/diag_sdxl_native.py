"""Usage: python scripts/diag_sdxl_native.py [scale=1.4], after diag_sdxl_pipeline.py.
SDXL at a native size: upsample render and generation mask by 1.4 (960x540 -> 1344x756, padded
to 1344x768, an SDXL training bucket), run our blended loop (strength 1.0, empty prompt, guidance
1.0, DDIM 50, sample-0 seed), downsample the decode to 960x540 and paste it inside mask_disocc.
Same LPIPS rule as diag_sdxl_pipeline.py; compares with its ours/sd15 columns.
Run from ~/sharp-repair."""

import sys
import time
from pathlib import Path

import lpips
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, "scripts")
from run_sharp import IMAGE_PATTERNS, image_path  # noqa: E402

from sharp_repair.inpaint.backbones import load_backbone  # noqa: E402
from sharp_repair.inpaint.blended_ldm import blended_inpaint  # noqa: E402
from sharp_repair.inpaint.sampling import pair_seed  # noqa: E402
from sharp_repair.utils import paths  # noqa: E402
from sharp_repair.utils.io import load_yaml, read_rgb  # noqa: E402

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.4
SMOKE = Path.home() / "smoke_sdxl/exp2_inpaint_2d/inpaint_sdxl"
OUT = Path.home() / f"diag_sdxl_x{SCALE}"
OUT.mkdir(exist_ok=True)
dev = "cuda"
bb = load_backbone(load_yaml("configs/inpaint/sdxl_inpaint.yaml"), dev)
loss = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(dev)
t = lambda a: torch.from_numpy(np.asarray(a)).permute(2, 0, 1).float().div(255)[None].to(dev)  # noqa: E731
prev = pd.read_csv(
    Path.home() / "diag_sdxl/diag.csv"
)  # from diag_sdxl_pipeline.py.set_index("pair")

rows = []
for pid in [s.strip() for s in open(SMOKE / "_pairs.txt") if s.strip()]:
    scene, frame = pid.split("__")[1], pid.split("__")[3]
    gt = read_rgb(image_path(Path.home() / "data/dl3dv", IMAGE_PATTERNS["dl3dv"], scene, frame))
    render = read_rgb(Path("outputs/exp1_dl3dv/sharp") / pid / paths.RENDER)
    H, W = render.shape[:2]
    mask = np.asarray(Image.open(Path("outputs/exp1_dl3dv/masks") / pid / paths.MASK_DISOCC)) > 127
    alpha = np.load(Path("outputs/exp1_dl3dv/sharp") / pid / paths.ALPHA)
    h, w = round(H * SCALE), round(W * SCALE)
    x = torch.from_numpy(render.copy()).permute(2, 0, 1).float()[None] / 255
    xb = F.interpolate(x, size=(h, w), mode="bicubic", align_corners=False).clamp(0, 1)[0]

    def up(m, size=(h, w)):
        t = F.interpolate(torch.from_numpy(m)[None, None].float(), size=size, mode="nearest")
        return t[0, 0] > 0.5

    g = torch.Generator(dev).manual_seed(pair_seed(pid, 0))
    t0 = time.time()
    res = blended_inpaint(bb, xb, up(mask), g, regenerate=up(alpha < 0.5))
    sec = time.time() - t0
    raw = F.interpolate(res.raw[:1].cpu(), size=(H, W), mode="area")[0]
    raw = (raw.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
    pred = np.where(mask[..., None], raw, render)
    m = torch.from_numpy(mask).to(dev)
    key = pid[-30:]
    row = {
        "pair": key,
        f"x{SCALE}": float(loss(t(pred) * 2 - 1, t(gt) * 2 - 1)[0, 0][m].mean()),
        "ours": prev.loc[key, "ours"],
        "sd15": prev.loc[key, "sd15"],
        "sec": round(sec, 1),
    }
    rows.append(row)
    print(row, flush=True)
    Image.fromarray(np.concatenate([pred, gt], 1)).save(OUT / f"{key}.jpg", quality=90)
df = pd.DataFrame(rows)
df.to_csv(OUT / "diag.csv", index=False)
print(df.drop(columns="pair").mean().round(4).to_string())
print(
    "better than ours",
    int((df[f"x{SCALE}"] < df.ours).sum()),
    "/",
    len(df),
    "| better than sd15",
    int((df[f"x{SCALE}"] < df.sd15).sum()),
)
print("DONE diag")
