"""Blended latent diffusion, implemented directly (not an off-the-shelf pipeline).

At each denoising step, the latent outside the mask is overwritten with a
correspondingly noised encoding of the render, so only the masked region is generated:

    z_{t-1} <- m * zhat_{t-1} + (1 - m) * q_{t-1}(E(x)),
    q_t(z) = sqrt(abar_t) z + sqrt(1 - abar_t) eps

with fresh noise eps at every step and the clean E(x) after the last one. Pixels outside the
pixel mask M are then copied from the render x, so they are bit-for-bit unchanged.

The latent mask m is M max-pooled to latent cells (a cell with any masked pixel is generated,
so one-pixel strips survive the 8x downsampling) and dilated by ``latent_dilate`` cells, which
gives the model room to blend into the surroundings before the pixel paste. ``regenerate``
marks extra pixels whose render is not usable as context (e.g. alpha < 0.5, which rasterizes
towards black and gets continued into the mask): they are generated too, but still pasted back
from the render, so only M changes. Images are padded
on the bottom/right to a multiple of ``backbone.multiple``; padded pixels do not exist, so they
are generated and cropped away.

The inpainting UNet also sees the image with its unknown part greyed out. ``masked_image``
(backbone config) sets which part: ``cells`` greys every generated latent cell, so the model sees
no context in the max-pooled, dilated region around a fragmented mask; ``pixels`` greys only the
pixels being generated (M plus ``regenerate``), so the rest of those cells shows the render. The
blend region m is the same either way.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class InpaintResult:
    images: torch.Tensor  # (K, 3, H, W) in [0, 1]: generated inside M, the render outside
    raw: torch.Tensor  # (K, 3, H, W) decoder output before the pixel paste (seam diagnostics)
    gen_mask: torch.Tensor  # (H, W) bool: pixels of the generated latent cells (m upsampled)


def pad_to_multiple(x: torch.Tensor, multiple: int, mode: str = "replicate") -> torch.Tensor:
    """Pad the last two dims (bottom/right) up to a multiple of ``multiple``."""
    h, w = x.shape[-2:]
    ph, pw = -h % multiple, -w % multiple
    if ph == pw == 0:
        return x
    if mode == "constant":
        return F.pad(x, (0, pw, 0, ph), value=1.0)
    return F.pad(x, (0, pw, 0, ph), mode=mode)


def latent_mask(mask: torch.Tensor, factor: int, dilate: int) -> torch.Tensor:
    """(1, 1, H, W) pixel mask -> (1, 1, H/factor, W/factor) float latent mask."""
    m = F.max_pool2d(mask.float(), factor)
    if dilate > 0:
        m = F.max_pool2d(m, 2 * dilate + 1, stride=1, padding=dilate)
    return m


def _randn(shape: tuple, generators: list[torch.Generator], device: torch.device) -> torch.Tensor:
    """One draw per generator, so sample k does not depend on what it is batched with."""
    return torch.cat(
        [torch.randn(shape, generator=g, device=g.device).to(device) for g in generators]
    )


@torch.inference_mode()
def blended_inpaint(
    backbone,
    image: torch.Tensor,
    mask: torch.Tensor,
    generator: torch.Generator | list[torch.Generator] | None = None,
    *,
    num_inference_steps: int | None = None,
    latent_dilate: int | None = None,
    regenerate: torch.Tensor | None = None,
) -> InpaintResult:
    """Inpaint ``mask`` of one image, one sample per generator.

    image: (3, H, W) float in [0, 1]. mask: (H, W) bool, True = generate and keep.
    regenerate: optional (H, W) bool, pixels generated as context only (not kept).
    generator: a torch.Generator or a list of them (K samples); None draws from the global RNG.
    Steps and dilation default to ``backbone.config``.
    """
    cfg = backbone.config
    steps = int(num_inference_steps or cfg.get("num_inference_steps", 50))
    dilate = int(cfg.get("latent_dilate", 1) if latent_dilate is None else latent_dilate)
    gens = generator if isinstance(generator, list) else [generator]
    if gens[0] is None:
        gens = [torch.Generator(device=backbone.device).manual_seed(int(torch.randint(2**31, ())))]
    k = len(gens)
    dev = backbone.device
    H, W = image.shape[-2:]
    image = image.to(dev, torch.float32)
    mask = mask.to(dev, torch.bool)
    if not mask.any():
        out = image[None].expand(k, -1, -1, -1).clone()
        return InpaintResult(out, out.clone(), torch.zeros_like(mask))

    x = pad_to_multiple(image[None], backbone.multiple)
    gen = mask if regenerate is None else mask | regenerate.to(dev, torch.bool)
    M = pad_to_multiple(gen[None, None].float(), backbone.multiple, mode="constant")
    m = latent_mask(M, backbone.factor, dilate)
    gen_px = F.interpolate(m, scale_factor=backbone.factor, mode="nearest") > 0.5

    z0 = backbone.encode(x)
    mode = cfg.get("masked_image", "cells")
    if mode not in ("cells", "pixels"):
        raise ValueError(f"masked_image must be 'cells' or 'pixels', not {mode!r}")
    grey = gen_px if mode == "cells" else M > 0.5
    z_masked = backbone.encode(torch.where(grey, 0.5, x))  # masked -> 0 in [-1, 1], as trained
    m_k, zm_k, z0_k = (v.expand(k, -1, -1, -1) for v in (m, z_masked, z0))

    sched = backbone.scheduler
    sched.set_timesteps(steps, device=dev)
    ts = sched.timesteps
    shape = tuple(z0.shape[1:])

    noise = _randn((1, *shape), gens, dev)
    z = noise * sched.init_noise_sigma
    z = m_k * z + (1 - m_k) * sched.add_noise(z0_k, noise, ts[:1].expand(k))
    for i, t in enumerate(ts):
        e = backbone.eps(sched.scale_model_input(z, t), t, m_k, zm_k)
        z = sched.step(e, t, z).prev_sample
        if i + 1 < len(ts):
            known = sched.add_noise(
                z0_k, _randn((1, *shape), gens, dev), ts[i + 1 : i + 2].expand(k)
            )
        else:
            known = z0_k
        z = m_k * z + (1 - m_k) * known

    raw = backbone.decode(z).clamp(0, 1)[..., :H, :W]
    images = torch.where(mask, raw, image)
    return InpaintResult(images, raw, gen_px[0, 0, :H, :W])
