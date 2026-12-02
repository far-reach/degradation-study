"""
Fixes the correlation length of the texture-noise family X (PRESPEC 2 and open
item 3) from the surface texture of the training-source images, before freeze and
without any model output.

Procedure (fixed here):
  1. Images: the validation split of every source in the all-sources POD split
     (the same images the pilot used to fit ATC thresholds).
  2. Luminance Y; remove illumination by subtracting a Gaussian low-pass (sigma 16 px).
  3. Replace annotated crack pixels (dilated by 3 px) with the median of the
     remaining pixels, so the estimate describes the background surface, not cracks.
  4. 2D autocorrelation by FFT; radial average; the correlation length of an image
     is the smallest lag at which the radial autocorrelation falls below 1/e.
  5. texture_sigma_px = median over all images of the correlation length, divided
     by 2, rounded to 0.1 px (see note).

Note: Gaussian-filtered white noise with filter sigma s has autocorrelation
exp(-r^2 / (4 s^2)), which reaches 1/e at r = 2 s. So sigma = length / 2.

    python src/texture_scale.py --pod-repo <pod repo> --data-root <crackseg9k>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter


def corr_length(Y, crack):
    Y = Y - gaussian_filter(Y, 16, mode="reflect")
    if crack.any():
        m = binary_dilation(crack, iterations=3)
        Y = Y.copy()
        Y[m] = np.median(Y[~m])
    Y = Y - Y.mean()
    F = np.fft.fft2(Y)
    ac = np.fft.ifft2(F * np.conj(F)).real
    ac = np.fft.fftshift(ac) / ac.flat[0]
    h, w = ac.shape
    yy, xx = np.indices(ac.shape)
    r = np.hypot(yy - h // 2, xx - w // 2).astype(int)
    prof = np.bincount(r.ravel(), ac.ravel()) / np.bincount(r.ravel())
    below = np.where(prof < 1 / np.e)[0]
    return float(below[0]) if len(below) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pod-repo", required=True, type=Path)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", default=Path("results/texture_scale.json"), type=Path)
    a = ap.parse_args()
    split = json.loads((a.pod_repo / "splits" / "all_sources.json").read_text(encoding="utf-8"))
    val = split["val"]
    L, per = [], {}
    for it in val:
        x = np.asarray(Image.open(a.data_root / it["img"]).convert("RGB"), dtype=np.float64) / 255
        Y = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
        g = np.asarray(Image.open(a.data_root / it["gt"]).convert("L")) > 127
        if g.shape != Y.shape:
            continue
        c = corr_length(Y, g)
        L.append(c)
        per.setdefault(it["source"], []).append(c)
    L = np.array(L, float)
    length = float(np.nanmedian(L))
    out = {"n_images": int(np.isfinite(L).sum()), "median_corr_length_px": length,
           "texture_sigma_px": round(length / 2, 1),
           "per_source_median_corr_length_px": {k: float(np.nanmedian(v)) for k, v in sorted(per.items())}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
