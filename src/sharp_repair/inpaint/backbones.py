"""Load a pretrained latent diffusion backbone from configs/inpaint/<name>.yaml.

The diffusion loop (``blended_ldm.py``) only sees a :class:`Backbone`: an encoder and decoder
between images in [0, 1] and latents, a noise predictor and a diffusers-style scheduler. Tests
build a toy Backbone with the same interface, so the loop can be checked on CPU with known
answers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch


@dataclass
class Backbone:
    name: str
    encode: Callable[[torch.Tensor], torch.Tensor]  # (B, 3, H, W) in [0, 1] -> (B, C, h, w)
    decode: Callable[[torch.Tensor], torch.Tensor]  # (B, C, h, w) -> (B, 3, H, W) in [0, 1]
    # eps(z_t, t, mask, z_masked): predicted noise for the scaled latent z_t at timestep t.
    # mask (B, 1, h, w) is 1 where content is generated; z_masked is the encoding of the image
    # with that region greyed out (the extra input of inpainting UNets; others ignore it).
    eps: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    scheduler: object  # diffusers scheduler: set_timesteps, timesteps, step, add_noise
    device: torch.device
    factor: int = 8  # pixels per latent cell
    multiple: int = 64  # image sides are padded to a multiple of this
    config: dict = field(default_factory=dict)


def _text_embedding(tokenizer, text_encoder, prompt: str, device: torch.device) -> torch.Tensor:
    ids = tokenizer(
        prompt,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(device)
    return text_encoder(ids)[0]


def _sdxl_text_embedding(tokenizers, text_encoders, prompt: str, device: torch.device):
    """(prompt_embeds, pooled) as in diffusers' SDXL encode_prompt: penultimate hidden states of
    both CLIP encoders concatenated, and the second encoder's projected pooled output."""
    hidden = []
    for tokenizer, text_encoder in zip(tokenizers, text_encoders, strict=True):
        ids = tokenizer(
            prompt,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        out = text_encoder(ids, output_hidden_states=True)
        hidden.append(out.hidden_states[-2])
    return torch.cat(hidden, -1), out[0]


def sdxl_time_ids(h: int, w: int) -> torch.Tensor:
    """SDXL size conditioning: original size, crop top-left, target size (no aesthetic score).
    Both sizes are the padded image we denoise, with no crop."""
    return torch.tensor([[h, w, 0, 0, h, w]], dtype=torch.float32)


@torch.inference_mode()
def load_backbone(config: dict, device: str = "cuda") -> Backbone:
    """Build a Backbone for a Stable Diffusion inpainting checkpoint (9-channel UNet).

    SD-1.x/2.x checkpoints use one CLIP text encoder; SDXL ones (UNet with ``text_time``
    added conditioning) use two plus size conditioning, which is set to the padded image size.
    Weights are pinned to ``config["revision"]``. Only the DDIM scheduler is supported, so a
    sample is a deterministic function of its seed. ``vae_dtype`` (default: ``dtype``) runs the
    autoencoder at another precision: SDXL's VAE overflows in float16.
    """
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    device = torch.device(device)
    cuda = device.type == "cuda"
    dtype = getattr(torch, config.get("dtype", "float16")) if cuda else torch.float32
    vae_dtype = (
        getattr(torch, config.get("vae_dtype", config.get("dtype", "float16")))
        if cuda
        else torch.float32
    )
    model_id, revision = config["model_id"], config.get("revision")
    kw = dict(revision=revision, use_safetensors=True)
    if config.get("variant"):
        kw["variant"] = config["variant"]
    if config.get("scheduler", "ddim") != "ddim":
        raise ValueError(f"unsupported scheduler {config['scheduler']!r}")

    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=vae_dtype, **kw)
    vae = vae.to(device).eval()
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=dtype, **kw)
    unet = unet.to(device).eval()
    if unet.config.in_channels != 9:
        raise ValueError(f"{model_id}: expected an inpainting UNet (9 input channels)")
    sdxl = unet.config.addition_embed_type == "text_time"
    scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler", revision=revision)

    cfg_scale = float(config.get("guidance_scale", 1.0))
    prompt, negative = config.get("prompt", ""), config.get("negative_prompt", "")
    if sdxl:
        toks = [
            CLIPTokenizer.from_pretrained(model_id, subfolder=s, revision=revision)
            for s in ("tokenizer", "tokenizer_2")
        ]
        encs = [
            cls.from_pretrained(model_id, subfolder=s, torch_dtype=dtype, **kw).to(device).eval()
            for cls, s in (
                (CLIPTextModel, "text_encoder"),
                (CLIPTextModelWithProjection, "text_encoder_2"),
            )
        ]
        cond, cond_pooled = _sdxl_text_embedding(toks, encs, prompt, device)
        if negative:
            uncond, uncond_pooled = _sdxl_text_embedding(toks, encs, negative, device)
        else:  # the SDXL pipeline's force_zeros_for_empty_prompt
            uncond, uncond_pooled = torch.zeros_like(cond), torch.zeros_like(cond_pooled)
        del encs
    else:
        tokenizer = CLIPTokenizer.from_pretrained(
            model_id, subfolder="tokenizer", revision=revision
        )
        text_encoder = CLIPTextModel.from_pretrained(
            model_id, subfolder="text_encoder", torch_dtype=dtype, **kw
        )
        text_encoder = text_encoder.to(device).eval()
        cond = _text_embedding(tokenizer, text_encoder, prompt, device)
        uncond = _text_embedding(tokenizer, text_encoder, negative, device)
        del text_encoder
    sf = vae.config.scaling_factor
    factor = 2 ** (len(vae.config.block_out_channels) - 1)

    def encode(x: torch.Tensor) -> torch.Tensor:
        z = vae.encode((x * 2 - 1).to(vae_dtype)).latent_dist.mean
        return z.float() * sf

    def decode(z: torch.Tensor) -> torch.Tensor:
        # One image at a time: the VAE decoder dominates peak memory at 960x576.
        out = [vae.decode((zi[None] / sf).to(vae_dtype)).sample.float() for zi in z]
        return (torch.cat(out) + 1) / 2

    def unet_eps(x: torch.Tensor, t: torch.Tensor, emb: torch.Tensor, pooled) -> torch.Tensor:
        if not sdxl:
            return unet(x, t, encoder_hidden_states=emb).sample.float()
        h, w = x.shape[-2] * factor, x.shape[-1] * factor
        time_ids = sdxl_time_ids(h, w).to(device, dtype).expand(len(x), -1)
        added = {"text_embeds": pooled, "time_ids": time_ids}
        return unet(x, t, encoder_hidden_states=emb, added_cond_kwargs=added).sample.float()

    def eps(z: torch.Tensor, t: torch.Tensor, mask: torch.Tensor, z_masked: torch.Tensor):
        x = torch.cat([z, mask, z_masked], 1).to(dtype)
        b = len(x)
        c = cond.expand(b, -1, -1)
        cp = cond_pooled.expand(b, -1) if sdxl else None
        if cfg_scale == 1.0:
            return unet_eps(x, t, c, cp)
        emb = torch.cat([uncond.expand(b, -1, -1), c])
        pooled = torch.cat([uncond_pooled.expand(b, -1), cp]) if sdxl else None
        e_u, e_c = unet_eps(torch.cat([x, x]), t, emb, pooled).chunk(2)
        return e_u + cfg_scale * (e_c - e_u)

    return Backbone(
        name=config["name"],
        encode=encode,
        decode=decode,
        eps=eps,
        scheduler=scheduler,
        device=device,
        factor=factor,
        multiple=int(config.get("pad_multiple", 64)),
        config=dict(config),
    )
