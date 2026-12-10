"""load_backbone on tiny random SD and SDXL inpainting checkpoints written to a temp dir (CPU,
no download): the loader wires text and size conditioning into the UNet, and the blended loop
runs end to end on it. Output quality is meaningless; shapes, conditioning and the outside-mask
contract are not.
"""

import json

import pytest
import torch

pytest.importorskip("diffusers")
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel  # noqa: E402
from transformers import (  # noqa: E402
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTextModelWithProjection,
    CLIPTokenizer,
)

from sharp_repair.inpaint.backbones import load_backbone, sdxl_time_ids  # noqa: E402
from sharp_repair.inpaint.blended_ldm import blended_inpaint  # noqa: E402

TEXT_DIM = 32
TIME_DIM = 8


def _tokenizer(path):
    vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1, "a</w>": 2, "b</w>": 3}
    (path / "vocab.json").write_text(json.dumps(vocab))
    (path / "merges.txt").write_text("#version: 0.2\n")
    tok = CLIPTokenizer(str(path / "vocab.json"), str(path / "merges.txt"), model_max_length=77)
    return tok


def _text_encoder(cls):
    torch.manual_seed(0)
    return cls(
        CLIPTextConfig(
            vocab_size=8,
            hidden_size=TEXT_DIM,
            intermediate_size=37,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=77,
            projection_dim=TEXT_DIM,
        )
    )


def _unet(sdxl: bool):
    torch.manual_seed(0)
    extra = (
        dict(
            addition_embed_type="text_time",
            addition_time_embed_dim=TIME_DIM,
            projection_class_embeddings_input_dim=TEXT_DIM + 6 * TIME_DIM,
        )
        if sdxl
        else {}
    )
    return UNet2DConditionModel(
        sample_size=8,
        in_channels=9,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(32, 64),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=TEXT_DIM * (2 if sdxl else 1),
        attention_head_dim=4,
        norm_num_groups=32,
        **extra,
    )


def tiny_checkpoint(root, sdxl: bool):
    torch.manual_seed(0)
    AutoencoderKL(
        block_out_channels=(32, 64),
        down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2,
        latent_channels=4,
        norm_num_groups=32,
        sample_size=32,
    ).save_pretrained(root / "vae")
    _unet(sdxl).save_pretrained(root / "unet")
    DDIMScheduler(beta_schedule="scaled_linear", steps_offset=1).save_pretrained(root / "scheduler")
    encoders = [("text_encoder", "tokenizer", CLIPTextModel)]
    if sdxl:
        encoders.append(("text_encoder_2", "tokenizer_2", CLIPTextModelWithProjection))
    for enc, tok, cls in encoders:
        _text_encoder(cls).save_pretrained(root / enc)
        (root / tok).mkdir()
        _tokenizer(root / tok).save_pretrained(root / tok)
    return str(root)


def _config(path, **kw):
    return {
        "name": "tiny",
        "model_id": path,
        "num_inference_steps": 3,
        "latent_dilate": 0,
        "pad_multiple": 8,
        **kw,
    }


@pytest.mark.parametrize("sdxl", [False, True])
@pytest.mark.parametrize("guidance", [1.0, 3.0])
def test_tiny_checkpoint_inpaints_and_keeps_outside(tmp_path, sdxl, guidance, monkeypatch):
    bb = load_backbone(
        _config(tiny_checkpoint(tmp_path, sdxl), guidance_scale=guidance), device="cpu"
    )
    assert bb.factor == 2
    calls = []
    forward = UNet2DConditionModel.forward

    def record(self, sample, timestep, encoder_hidden_states, **kw):
        calls.append((sample.shape, encoder_hidden_states.shape, kw.get("added_cond_kwargs")))
        return forward(self, sample, timestep, encoder_hidden_states, **kw)

    monkeypatch.setattr(UNet2DConditionModel, "forward", record)
    H, W = 30, 44  # padded to 32 x 48 -> latent 16 x 24
    image = torch.rand(3, H, W, generator=torch.Generator().manual_seed(0))
    mask = torch.zeros(H, W, dtype=torch.bool)
    mask[4:14, 6:30] = True
    gens = [torch.Generator().manual_seed(s) for s in (1, 2)]
    res = blended_inpaint(bb, image, mask, gens)

    assert res.images.shape == (2, 3, H, W)
    assert torch.equal(res.images[:, :, ~mask], image[:, ~mask].expand(2, -1, -1))
    assert torch.isfinite(res.raw).all()
    assert len(calls) == 3
    b = 2 * (2 if guidance != 1.0 else 1)
    sample, hidden, added = calls[0]
    assert sample == (b, 9, 16, 24)
    assert hidden == (b, 77, TEXT_DIM * (2 if sdxl else 1))
    if sdxl:
        assert added["text_embeds"].shape == (b, TEXT_DIM)
        assert torch.equal(added["time_ids"][0].float(), sdxl_time_ids(32, 48)[0])
    else:
        assert added is None


def test_sdxl_empty_negative_prompt_is_zeros(tmp_path, monkeypatch):
    """With guidance, an empty negative prompt conditions on zeros, as the SDXL pipeline does."""
    bb = load_backbone(_config(tiny_checkpoint(tmp_path, True), guidance_scale=2.0), device="cpu")
    seen = []
    forward = UNet2DConditionModel.forward

    def record(self, sample, timestep, encoder_hidden_states, **kw):
        seen.append((encoder_hidden_states, kw["added_cond_kwargs"]["text_embeds"]))
        return forward(self, sample, timestep, encoder_hidden_states, **kw)

    monkeypatch.setattr(UNet2DConditionModel, "forward", record)
    image = torch.rand(3, 16, 16)
    mask = torch.zeros(16, 16, dtype=torch.bool)
    mask[:8] = True
    blended_inpaint(bb, image, mask, torch.Generator().manual_seed(0))
    hidden, pooled = seen[0]
    assert hidden[0].abs().max() == 0 and pooled[0].abs().max() == 0  # uncond half
    assert hidden[1].abs().max() > 0 and pooled[1].abs().max() > 0  # cond half ("" encoded)


def test_sdxl_text_embedding_matches_diffusers_pipeline(tmp_path):
    """Our prompt embedding equals StableDiffusionXLInpaintPipeline.encode_prompt's."""
    from diffusers import StableDiffusionXLInpaintPipeline

    from sharp_repair.inpaint.backbones import _sdxl_text_embedding

    root = tiny_checkpoint(tmp_path, True)
    pipe = StableDiffusionXLInpaintPipeline(
        vae=AutoencoderKL.from_pretrained(root, subfolder="vae"),
        text_encoder=CLIPTextModel.from_pretrained(root, subfolder="text_encoder"),
        text_encoder_2=CLIPTextModelWithProjection.from_pretrained(
            root, subfolder="text_encoder_2"
        ),
        tokenizer=CLIPTokenizer.from_pretrained(root, subfolder="tokenizer"),
        tokenizer_2=CLIPTokenizer.from_pretrained(root, subfolder="tokenizer_2"),
        unet=UNet2DConditionModel.from_pretrained(root, subfolder="unet"),
        scheduler=DDIMScheduler.from_pretrained(root, subfolder="scheduler"),
        requires_aesthetics_score=False,
    )
    for prompt in ("", "a b"):
        ref, _, ref_pooled, _ = pipe.encode_prompt(
            prompt, device="cpu", do_classifier_free_guidance=False
        )
        ours, pooled = _sdxl_text_embedding(
            [pipe.tokenizer, pipe.tokenizer_2],
            [pipe.text_encoder, pipe.text_encoder_2],
            prompt,
            "cpu",
        )
        assert torch.allclose(ours, ref) and torch.allclose(pooled, ref_pooled)
    # size conditioning: the pipeline's add_time_ids for an uncropped H x W image
    size = (576, 960)
    ids = pipe._get_add_time_ids(
        size, (0, 0), size, 6.0, 2.5, size, (0, 0), size, torch.float32, TEXT_DIM
    )[0]
    assert torch.equal(ids, sdxl_time_ids(576, 960))
