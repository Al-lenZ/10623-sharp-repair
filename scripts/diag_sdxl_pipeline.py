"""Usage, after `backbone_jobs.sh smoke sdxl`: python scripts/diag_sdxl_pipeline.py
Is SDXL's poor smoke result our loop or the model? Same pairs, same generated region:
ours (smoke inpaint_0) vs diffusers' StableDiffusionXLInpaintPipeline at strength 1.0 and 0.99
(empty prompt, guidance 1.0, DDIM 50), pixels outside the mask pasted back; SD-1.5 for reference.
Scores LPIPS-Alex (spatial map averaged in mask_disocc) against GT. Run from ~/sharp-repair."""

import sys
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, StableDiffusionXLInpaintPipeline
from PIL import Image

sys.path.insert(0, "scripts")
from run_sharp import IMAGE_PATTERNS, image_path  # noqa: E402

from sharp_repair.inpaint.blended_ldm import latent_mask, pad_to_multiple  # noqa: E402
from sharp_repair.inpaint.sampling import pair_seed  # noqa: E402
from sharp_repair.utils import paths  # noqa: E402
from sharp_repair.utils.io import load_yaml, read_rgb  # noqa: E402

SMOKE = Path.home() / "smoke_sdxl/exp2_inpaint_2d/inpaint_sdxl"
OUT = Path.home() / "diag_sdxl"
OUT.mkdir(exist_ok=True)
cfg = load_yaml("configs/inpaint/sdxl_inpaint.yaml")
dev = "cuda"
pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
    cfg["model_id"], revision=cfg["revision"], variant="fp16", torch_dtype=torch.float16
).to(dev)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
pipe.vae.register_to_config(force_upcast=True)  # as our loader: VAE in fp32
loss = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(dev)
t = lambda a: torch.from_numpy(np.asarray(a)).permute(2, 0, 1).float().div(255)[None].to(dev)  # noqa: E731

ids = [s.strip() for s in open(SMOKE / "_pairs.txt") if s.strip()]
ids = [i for i in ids if (SMOKE / i / "inpaint_0.png").exists()]
rows = []
for pid in ids:
    scene, frame = pid.split("__")[1], pid.split("__")[3]
    gt = read_rgb(image_path(Path.home() / "data/dl3dv", IMAGE_PATTERNS["dl3dv"], scene, frame))
    render = read_rgb(Path("outputs/exp1_dl3dv/sharp") / pid / paths.RENDER)
    H, W = render.shape[:2]
    if gt.shape[:2] != (H, W):
        gt = np.asarray(Image.fromarray(gt).resize((W, H), Image.BICUBIC))
    mask = np.asarray(Image.open(Path("outputs/exp1_dl3dv/masks") / pid / paths.MASK_DISOCC)) > 127
    alpha = np.load(Path("outputs/exp1_dl3dv/sharp") / pid / paths.ALPHA)
    gen = torch.from_numpy(mask | (alpha < 0.5))[None, None].float()
    Mp = pad_to_multiple(gen, 64, mode="constant")
    cells = F.interpolate(latent_mask(Mp, 8, 0), scale_factor=8, mode="nearest")[0, 0]
    x = pad_to_multiple(torch.from_numpy(render.copy()).permute(2, 0, 1).float()[None] / 255, 64)
    img = Image.fromarray((x[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
    mimg = Image.fromarray((cells.numpy() * 255).astype(np.uint8))
    preds = {
        "ours": read_rgb(SMOKE / pid / "inpaint_0.png"),
        "sd15": read_rgb(Path("outputs/exp2_inpaint_2d/inpaint_sd15_dil0") / pid / "inpaint_0.png"),
    }
    for s in (1.0, 0.99):
        g = torch.Generator(dev).manual_seed(pair_seed(pid, 0))
        o = pipe(
            prompt="",
            image=img,
            mask_image=mimg,
            height=x.shape[-2],
            width=x.shape[-1],
            strength=s,
            guidance_scale=1.0,
            num_inference_steps=50,
            generator=g,
        ).images[0]
        o = np.asarray(o)[:H, :W]
        preds[f"pipe_s{s}"] = np.where(mask[..., None], o, render)
    m = torch.from_numpy(mask).to(dev)
    row = {"pair": pid[-30:]}
    for k, p in preds.items():
        row[k] = float(loss(t(p) * 2 - 1, t(gt) * 2 - 1)[0, 0][m].mean())
    rows.append(row)
    print(row, flush=True)
    Image.fromarray(
        np.concatenate(
            [render, preds["sd15"], preds["ours"], preds["pipe_s1.0"], preds["pipe_s0.99"], gt], 1
        )
    ).resize((W * 3, H // 2)).save(OUT / f"{pid[-30:]}.jpg", quality=88)
import pandas as pd  # noqa: E402

df = pd.DataFrame(rows)
print(df.drop(columns="pair").mean().round(4).to_string())
df.to_csv(OUT / "diag.csv", index=False)
print("DONE diag")
