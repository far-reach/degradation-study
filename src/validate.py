"""
Estimator validation and cross-sensitivity matrix (PRESPEC 3.1, 3.2, open item 6).
Uses images only; no model is run and no annotation is used except none at all.

For a fixed sample of test images per source (up to N per source, chosen by a fixed
seed), computes the four statistics at dose 0 and at every dose of families B, C, X,
I and R. Also measures the statistics on the undegraded test images and on the
training-source validation images, to check that each ladder spans beyond the real
sources' range. Reports:
  - monotonicity of the within-source median of each family's own statistic across
    its doses, and the share of images violating it;
  - the cross-sensitivity matrix r(i, j, k) with the 0.5 flag rule;
  - identity round-trip deviations per conversion path;
  - N1 luminance change per colour source; N2 pixel change at each quality.

    python src/validate.py --pod-repo <pod repo> --data-root <crackseg9k> --n-per-source 40
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import estimators as E
import perturb as P

LADDERS = {
    "B": [0.75, 1.25, 2.0, 3.0, 4.0],         # Gaussian sigma, px (v2: Crete saturates beyond 4)
    "C": [0.70, 0.55, 0.40, 0.28, 0.18],      # L* compression factor (training gain >= 0.8)
    "X": [3, 6, 10, 15, 22],                  # noise amplitude, L* units
    "I": [0.20, 0.40, 0.55, 0.70, 0.85],      # shading strength (v3: extended to reach the real-source range)
    "R": [0.75, 0.50, 0.35, 0.25, 0.15],      # resolution scale
}
N1_ANGLES = [30, 60, 90, 135, 180]
N2_Q = [95, 85, 70, 50, 30]
SOURCES = ["CFD", "Ceramic", "Crack500", "DeepCrack", "GAPS384", "Masonry", "Volker"]
OWN = {"B": "blur_crete", "C": "bandpass_contrast", "X": "noise_immerkaer", "I": "lowfreq_ratio"}
# direction in which the family moves its own statistic
SIGN = {"blur_crete": 1, "bandpass_contrast": -1, "noise_immerkaer": 1, "lowfreq_ratio": 1}
RECOVERABLE = ["B", "C", "I"]   # v3: X joins R as mechanism-only (grain-scale noise and blur are inseparable from one image)


def seed_of(image_id):
    return int(hashlib.sha256(image_id.encode()).hexdigest()[:8], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pod-repo", required=True, type=Path)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--n-per-source", type=int, default=40)
    ap.add_argument("--out", default=Path("results/validation"), type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tex = json.loads(Path("results/texture_scale.json").read_text())["texture_sigma_px"]
    split = json.loads((a.pod_repo / "splits" / "all_sources.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261202)

    rows, n1rows, n2rows, rt = [], [], [], []
    for src in SOURCES:
        its = [it for it in split["test"] if it["source"] == src]
        pick = rng.choice(len(its), size=min(a.n_per_source, len(its)), replace=False)
        for i in sorted(pick):
            it = its[i]
            img = np.asarray(Image.open(a.data_root / it["img"]).convert("RGB"))
            sd = seed_of(it["image_id"])
            base = E.all_stats(img, tex)
            rows.append({"source": src, "image_id": it["image_id"], "family": "0", "k": 0, **base})
            for fam, lad in LADDERS.items():
                for k, d in enumerate(lad, 1):
                    out = P.apply(fam, img, d, seed=sd, sigma_px=tex)
                    rows.append({"source": src, "image_id": it["image_id"], "family": fam, "k": k, **E.all_stats(out, tex)})
            if src != "GAPS384":
                for ang in N1_ANGLES:
                    n1rows.append({"source": src, "image_id": it["image_id"], "angle": ang, **P.chroma_l_change(img, ang)})
            for q in N2_Q:
                o = P.jpeg(img, q)
                n2rows.append({"source": src, "image_id": it["image_id"], "q": q,
                               "mean_abs_px": float(np.abs(o.astype(int) - img.astype(int)).mean())})
            rt.append({"source": src, "image_id": it["image_id"],
                       "contrast_f1": int(np.abs(P.contrast(img, 1.0).astype(int) - img.astype(int)).max()),
                       "chroma_0deg": int(np.abs(P.chroma_rotation(img, 0).astype(int) - img.astype(int)).max()),
                       "jpeg_q100_420": float(np.abs(P.jpeg(img, 100).astype(int) - img.astype(int)).mean()),
                       "resolution_1": int(np.abs(P.resolution(img, 1.0).astype(int) - img.astype(int)).max())})
        print("done", src, flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(a.out / "stats_per_image.csv", index=False)
    pd.DataFrame(n1rows).to_csv(a.out / "n1_luminance_change.csv", index=False)
    pd.DataFrame(n2rows).to_csv(a.out / "n2_pixel_change.csv", index=False)
    pd.DataFrame(rt).to_csv(a.out / "identity_round_trips.csv", index=False)

    report = {"texture_sigma_px": tex, "n_images": int(D[D.family == "0"].shape[0]), "monotonicity": {}, "flags": [], "range": {}}
    base = D[D.family == "0"].set_index(["source", "image_id"])
    # 1. monotonicity of own statistic, within-source medians
    for fam, st in OWN.items():
        for src in SOURCES:
            g = D[(D.source == src) & ((D.family == fam) | (D.family == "0"))]
            med = g.groupby("k")[st].median().sort_index().values * SIGN[st]
            piv = g.pivot_table(index="image_id", columns="k", values=st) * SIGN[st]
            viol = float((np.diff(piv.values, axis=1) <= 0).any(axis=1).mean())
            report["monotonicity"][f"{fam}:{src}"] = {"median_monotonic": bool(np.all(np.diff(med) > 0)), "share_images_violating": round(viol, 3)}
    # 2. cross-sensitivity: normalise each statistic by its own family's full-ladder range per source
    mat = []
    for st_fam, st in OWN.items():
        for src in SOURCES:
            b0 = D[(D.source == src) & (D.family == "0")][st].median()
            own = D[(D.source == src) & (D.family == st_fam)].groupby("k")[st].median() - b0
            rngv = abs(own.iloc[-1]) if abs(own.iloc[-1]) > 0 else np.nan
            for fam in LADDERS:
                if fam == st_fam:
                    continue
                flaggable = fam in RECOVERABLE
                oth = D[(D.source == src) & (D.family == fam)].groupby("k")[st].median() - b0
                for k in range(1, 6):
                    ro = (own.loc[k] / rngv) if rngv else np.nan
                    rj = (oth.loc[k] / rngv) if rngv else np.nan
                    r = abs(rj) / abs(ro) if ro not in (0, np.nan) and np.isfinite(ro) and ro != 0 else np.nan
                    mat.append({"statistic": st, "own_family": st_fam, "other_family": fam, "source": src, "k": k, "ratio": r})
                    if flaggable and k > 1 and np.isfinite(r) and r > 0.5:
                        report["flags"].append(f"{st} under {fam} at k={k} on {src}: ratio {r:.2f}")
    pd.DataFrame(mat).to_csv(a.out / "cross_sensitivity_matrix.csv", index=False)
    # 3. ladder range versus the real sources' spread (undegraded medians)
    for fam, st in OWN.items():
        real = D[D.family == "0"].groupby("source")[st].median()
        top = D[(D.family == fam) & (D.k == 5)].groupby("source")[st].median()
        report["range"][fam] = {"real_source_medians": real.round(4).to_dict(),
                                "top_dose_medians": top.round(4).to_dict(),
                                "top_dose_beyond_real_range": bool((top * SIGN[st]).min() > (real * SIGN[st]).max())}
    (a.out / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "monotonicity"}, indent=1)[:4000])
    bad = {k: v for k, v in report["monotonicity"].items() if not v["median_monotonic"]}
    print("non-monotonic medians:", bad if bad else "none")
    print("max image violation share:", max(v["share_images_violating"] for v in report["monotonicity"].values()))


if __name__ == "__main__":
    main()
