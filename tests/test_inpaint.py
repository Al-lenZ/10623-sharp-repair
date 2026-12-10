"""Blended latent diffusion on toy masks with known answers (CPU, no model download).

The toy backbone's VAE is exact on images that are constant on 8x8 blocks, and its noise
predictor is either an oracle that pulls the latent towards a known target (so the answer
inside the mask is known) or zero (so the sample depends only on the seed).
"""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("diffusers")
from diffusers import DDIMScheduler  # noqa: E402

from sharp_repair.inpaint.backbones import Backbone  # noqa: E402
from sharp_repair.inpaint.blended_ldm import blended_inpaint, latent_mask  # noqa: E402
from sharp_repair.inpaint.sampling import pair_seed, sample_k  # noqa: E402

F8 = 8
H, W = 40, 72  # not multiples of 16: exercises padding


def block_image(seed: int, h: int = H, w: int = W) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    blocks = torch.rand(3, -(-h // F8), -(-w // F8), generator=g)
    return blocks.repeat_interleave(F8, 1).repeat_interleave(F8, 2)[:, :h, :w].contiguous()


def toy_backbone(target: torch.Tensor | None = None, steps: int = 20) -> Backbone:
    """target: (1, 3, Hp, Wp) image the oracle steers towards; None = zero noise prediction."""
    sched = DDIMScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        set_alpha_to_one=True,  # last step lands exactly on the predicted x0
        steps_offset=1,
    )

    def encode(x):
        p = F.avg_pool2d(x, F8)
        return torch.cat([p, p.mean(1, keepdim=True)], 1)

    def decode(z):
        return F.interpolate(z[:, :3], scale_factor=F8, mode="nearest")

    z_star = None if target is None else encode(target)

    def eps(z, t, mask, z_masked):
        assert mask.shape[1] == 1 and z_masked.shape == z.shape
        if z_star is None:
            return torch.zeros_like(z)
        abar = sched.alphas_cumprod[int(t)]
        return (z - abar.sqrt() * z_star) / (1 - abar).sqrt()

    return Backbone(
        name="toy",
        encode=encode,
        decode=decode,
        eps=eps,
        scheduler=sched,
        device=torch.device("cpu"),
        factor=F8,
        multiple=16,
        config={"num_inference_steps": steps, "latent_dilate": 1},
    )


def block_mask(r0, r1, c0, c1) -> torch.Tensor:
    m = torch.zeros(H, W, dtype=torch.bool)
    m[r0 * F8 : r1 * F8, c0 * F8 : c1 * F8] = True
    return m


def padded(img: torch.Tensor) -> torch.Tensor:
    return F.pad(img[None], (0, -W % 16, 0, -H % 16), mode="replicate")


def test_oracle_recovers_gt_inside_and_keeps_render_outside():
    gt = block_image(0)
    mask = block_mask(1, 3, 2, 6)
    render = torch.where(mask, 0.0, gt)  # the regression fill is wrong inside the mask
    res = blended_inpaint(
        toy_backbone(target=padded(gt)), render, mask, torch.Generator().manual_seed(0)
    )
    out = res.images[0]
    assert torch.allclose(out[:, mask], gt[:, mask], atol=1e-5)
    assert torch.equal(out[:, ~mask], render[:, ~mask])


def test_latent_outside_generated_cells_is_the_render():
    """Blending: wherever m = 0 the final latent is E(render), even if the model wants otherwise."""
    render, other = block_image(1), block_image(2)
    mask = block_mask(2, 3, 3, 5)
    res = blended_inpaint(
        toy_backbone(target=padded(other)), render, mask, torch.Generator().manual_seed(0)
    )
    keep = ~res.gen_mask
    assert keep.any()
    assert torch.allclose(res.raw[0][:, keep], render[:, keep], atol=1e-5)
    # ... and inside the generated cells the model's target won.
    assert torch.allclose(res.raw[0][:, res.gen_mask], other[:, res.gen_mask], atol=1e-5)


def test_known_latent_is_noised_to_each_step_level():
    """Eq. 1: outside m the latent entering step t is q_t(E(x)) = sqrt(abar_t) E(x) + noise."""
    h = w = 160
    render = block_image(9, h, w)
    mask = torch.zeros(h, w, dtype=torch.bool)
    mask[:16, :16] = True
    bb = toy_backbone()
    z0 = bb.encode(render[None])
    seen = []

    def record(z, t, m, zm):
        seen.append((int(t), z.clone(), m.clone()))
        return torch.zeros_like(z)

    bb.eps = record
    blended_inpaint(bb, render, mask, torch.Generator().manual_seed(0))
    for t, z, m in seen[:: len(seen) // 5]:
        abar = float(bb.scheduler.alphas_cumprod[t])
        keep = (m == 0).expand_as(z)
        resid = (z - abar**0.5 * z0)[keep]
        assert abs(float(resid.mean())) < 0.1, t
        assert float(resid.std()) == pytest.approx((1 - abar) ** 0.5, rel=0.15), t


def test_regenerated_context_is_generated_but_not_kept():
    """Black (uncovered) context next to the mask is greyed out for the model, then pasted back."""
    gt = block_image(10)
    mask = block_mask(1, 3, 2, 4)
    black = block_mask(1, 3, 4, 6)
    render = torch.where(mask | black, 0.0, gt)
    bb = toy_backbone(target=padded(gt))
    seen = []

    def record(z, t, m, zm):
        seen.append(zm.clone())
        return bb_eps(z, t, m, zm)

    bb_eps, bb.eps = bb.eps, record
    res = blended_inpaint(bb, render, mask, torch.Generator().manual_seed(0), regenerate=black)
    assert res.gen_mask[black].all()
    out = res.images[0]
    assert torch.allclose(out[:, mask], gt[:, mask], atol=1e-5)
    assert torch.equal(out[:, ~mask], render[:, ~mask])  # the black pixels stay the render
    assert torch.allclose(res.raw[0][:, black], gt[:, black], atol=1e-5)  # ... but were generated
    grey = bb.encode(torch.full((1, 3, 16, 16), 0.5))[0, :, 0, 0]
    assert torch.allclose(seen[0][0, :, 1, 4], grey)  # the model saw grey, not black, there


@pytest.mark.parametrize("mode", ["cells", "pixels"])
def test_masked_image_mode_sets_what_the_model_sees(mode):
    """A dilated cell with no masked pixel is grey for 'cells' and shows the render for 'pixels';
    masked cells are grey either way, and the blend region does not change."""
    render = block_image(11)
    mask = block_mask(2, 3, 3, 4)  # one latent cell (row 2, col 3); dilation adds its neighbours
    bb = toy_backbone()
    bb.config["masked_image"] = mode
    seen = []

    def record(z, t, m, zm):
        seen.append((m.clone(), zm.clone()))
        return torch.zeros_like(z)

    bb.eps = record
    res = blended_inpaint(bb, render, mask, torch.Generator().manual_seed(0))
    m, zm = seen[0]
    grey = bb.encode(torch.full((1, 3, 16, 16), 0.5))[0, :, 0, 0]
    assert m[0, 0, 2, 3] == 1 and m[0, 0, 2, 4] == 1  # masked cell and a dilated neighbour
    assert torch.allclose(zm[0, :, 2, 3], grey)
    neighbour = bb.encode(render[None])[0, :, 2, 4]
    assert torch.allclose(zm[0, :, 2, 4], grey if mode == "cells" else neighbour)
    assert torch.equal(res.images[0][:, ~mask], render[:, ~mask])


def test_empty_mask_returns_render_without_sampling():
    bb = toy_backbone()
    bb.eps = lambda *a: pytest.fail("eps called for an empty mask")
    render = block_image(3)
    res = blended_inpaint(bb, render, torch.zeros(H, W, dtype=torch.bool))
    assert torch.equal(res.images[0], render)


def test_seeds_are_reproducible_and_differ():
    bb, render = toy_backbone(), block_image(4)
    mask = block_mask(0, 2, 0, 3)
    a = blended_inpaint(bb, render, mask, torch.Generator().manual_seed(7)).images
    b = blended_inpaint(bb, render, mask, torch.Generator().manual_seed(7)).images
    c = blended_inpaint(bb, render, mask, torch.Generator().manual_seed(8)).images
    assert torch.equal(a, b)
    assert not torch.allclose(a[:, :, mask], c[:, :, mask])
    assert torch.equal(c[0][:, ~mask], render[:, ~mask])


def test_sample_j_independent_of_batching():
    bb, render = toy_backbone(), block_image(5)
    mask = block_mask(1, 4, 1, 4)
    k4 = sample_k(bb, render, mask, k=4, seed=10, batch_size=4).images
    k4_b1 = sample_k(bb, render, mask, k=4, seed=10, batch_size=1).images
    k2 = sample_k(bb, render, mask, k=2, seed=10).images
    single = blended_inpaint(bb, render, mask, torch.Generator().manual_seed(12)).images[0]
    assert torch.allclose(k4, k4_b1, atol=1e-6)
    assert torch.allclose(k4[:2], k2, atol=1e-6)
    assert torch.allclose(k4[2], single, atol=1e-6)
    assert not torch.allclose(k4[0], k4[1])


def test_thin_strip_survives_downsampling_and_dilation():
    """A one-pixel border strip (like the out-of-frustum masks) still gets generated cells."""
    mask = torch.zeros(H, W, dtype=torch.bool)
    mask[:, W - 1] = True
    for d, cells in ((0, 1), (1, 2)):
        m = latent_mask(F.pad(mask[None, None].float(), (0, -W % 16, 0, -H % 16)), F8, d)
        cols = m[0, 0].amax(0).nonzero().flatten().tolist()
        assert cols[-1] - cols[0] + 1 == cells + (d > 0)  # strip cell, +d each side (clipped)
    res = blended_inpaint(toy_backbone(), block_image(6), mask, torch.Generator().manual_seed(0))
    assert res.gen_mask[mask].all()
    assert res.images.shape == (1, 3, H, W)


def test_pair_seed_is_stable_and_distinct():
    a = pair_seed("dl3dv__s__frame_1__frame_2")
    assert a == pair_seed("dl3dv__s__frame_1__frame_2")
    assert a != pair_seed("dl3dv__s__frame_1__frame_3")
    assert a != pair_seed("dl3dv__s__frame_1__frame_2", seed=1)
