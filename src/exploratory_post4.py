"""
POST-FREEZE EXPLORATORY 4 (2026-12-02, partner's fourth review). Not pre-specified.
Images and masks only, no model output.
Per test image of the six colour sources: mean CIELAB a*b* vector on annotated crack
pixels, and on background pixels 4 to 15 px from the nearest crack pixel (outside the
3 px false-call tolerance). Offset = |crack - background| in a*b* (a global hue
rotation by theta turns this vector without shortening it, so it moves by
2|offset|sin(theta/2): magnitude predicts disruption, not sign). Also the background
chroma magnitude |background a*b*| and the per-pixel channel spread. Source medians
ranked (descriptive, six sources) against the N1 change in T at 135 and 180 degrees
and the mean over the five angles (exploratory_post3.json).
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr
from skimage import color

split = json.loads((Path(__import__("os").environ["POD_REPO"]) / "splits" / "all_sources.json").read_text(encoding="utf-8"))
root = Path(json.loads(Path("../pod-work/runs/all_sources__unet-resnet34__seed20261126/manifest.json").read_text())["args"]["data_root"])
COLOUR = ["CFD", "Ceramic", "Crack500", "DeepCrack", "Masonry", "Volker"]
vals = {s: {"offset": [], "bg_chroma": [], "spread": []} for s in COLOUR}
for it in split["test"]:
    s = it["source"]
    if s not in COLOUR:
        continue
    rgb = np.asarray(Image.open(root / it["img"]).convert("RGB"))
    gt = np.array(Image.open(root / it["gt"]).convert("L")) > 127
    if gt.sum() < 10:
        continue
    lab = color.rgb2lab(rgb / 255.0)
    d = distance_transform_edt(~gt)
    ring = (d > 3) & (d <= 15)
    if ring.sum() < 10:
        continue
    c = lab[gt][:, 1:].mean(0)
    b = lab[ring][:, 1:].mean(0)
    vals[s]["offset"].append(float(np.linalg.norm(c - b)))
    vals[s]["bg_chroma"].append(float(np.linalg.norm(b)))
    vals[s]["spread"].append(float((rgb.max(2).astype(int) - rgb.min(2)).mean()))
med = {s: {k: round(float(np.median(v)), 2) for k, v in d_.items()} | {"n": len(d_["offset"])} for s, d_ in vals.items()}
p3 = json.loads(Path("results/study/analysis/exploratory_post3.json").read_text())["P8"]
eff = {s: {"T135": p3[f"{s} 135"]["mean"], "T180": p3[f"{s} 180"]["mean"],
           "T_mean5": round(float(np.mean([p3[f"{s} {a}"]["mean"] for a in [30, 60, 90, 135, 180]])), 3)} for s in COLOUR}
rank = {}
for pred in ["offset", "bg_chroma", "spread"]:
    for e in ["T135", "T180", "T_mean5"]:
        x = [med[s][pred] for s in COLOUR]
        y = [eff[s][e] for s in COLOUR]
        xm = [med[s][pred] for s in COLOUR if s != "Masonry"]
        ym = [eff[s][e] for s in COLOUR if s != "Masonry"]
        rank[f"{pred} vs {e}"] = {"all6": round(float(spearmanr(x, y)[0]), 3), "without_Masonry": round(float(spearmanr(xm, ym)[0]), 3)}
out = {"source_medians": med, "N1_effect": eff, "spearman": rank}
Path("results/study/analysis/exploratory_post4.json").write_text(json.dumps(out, indent=1))
for s in COLOUR:
    print(s, med[s], eff[s])
for k, v in rank.items():
    print(k, v)
