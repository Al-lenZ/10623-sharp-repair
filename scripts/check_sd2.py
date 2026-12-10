"""Integrity checks for the sd2 runs, as check_sd15_dil0.json: same pairs and seeds as sd15_dil0,
bit-exact render outside mask_disocc, Exp 3 samples 0-1 vs Exp 2, generated area / mask."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path("outputs")
out = {}


def load(p):
    return np.asarray(Image.open(p).convert("RGB"))


for exp, K in (("exp2_inpaint_2d", 2), ("exp3_diversity", 8)):
    new, old = OUT / exp / "inpaint_sd2", OUT / exp / "inpaint_sd15_dil0"
    pn = [s.strip() for s in open(new / "_pairs.txt") if s.strip()]
    po = [s.strip() for s in open(old / "_pairs.txt") if s.strip()]
    seed_mm, not_exact, gen = 0, [], defaultdict(list)
    for pid in pn:
        mn, mo = json.load(open(new / pid / "meta.json")), json.load(open(old / pid / "meta.json"))
        seed_mm += mn["seeds"] != mo["seeds"]
        render = load(OUT / "exp1_dl3dv/sharp" / pid / "render.png")
        mask = np.asarray(Image.open(OUT / "exp1_dl3dv/masks" / pid / "mask_disocc.png")) > 127
        for k in range(K):
            if not np.array_equal(load(new / pid / f"inpaint_{k}.png")[~mask], render[~mask]):
                not_exact.append(f"{pid}:{k}")
        if mn["mask_frac"] > 0:
            gen[mn["bin"]].append(mn["gen_frac"] / mn["mask_frac"])
    out[exp] = dict(
        pairs_new=len(pn),
        same_pairs=sorted(pn) == sorted(po),
        seed_mismatches=int(seed_mm),
        outside_mask_not_exact=not_exact,
        median_gen_over_mask={b: round(float(np.median(v)), 2) for b, v in sorted(gen.items())},
    )
d = []
for pid in [s.strip() for s in open(OUT / "exp3_diversity/inpaint_sd2/_pairs.txt") if s.strip()]:
    for k in (0, 1):
        a = load(OUT / "exp3_diversity/inpaint_sd2" / pid / f"inpaint_{k}.png").astype(int)
        b = load(OUT / "exp2_inpaint_2d/inpaint_sd2" / pid / f"inpaint_{k}.png").astype(int)
        d.append((np.abs(a - b).mean(), np.abs(a - b).max()))
out["exp3_vs_exp2_samples01"] = dict(
    mean_abs=round(float(np.mean([x[0] for x in d])), 3), max_abs=int(max(x[1] for x in d))
)
json.dump(out, open(OUT / "exp2_inpaint_2d/check_sd2.json", "w"), indent=1)
print(json.dumps(out, indent=1))
