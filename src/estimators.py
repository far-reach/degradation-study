"""
Image statistics that index the doses of the recoverable families (PRESPEC 3.1).
All operate on luminance Y = 0.299 R + 0.587 G + 0.114 B in [0, 1].

  blur_crete   Crete, Dolmiere, Ladret, Nicolas (2007), Proc SPIE 6492, 64920I,
               doi 10.1117/12.702790: no-reference blur metric in [0, 1], 0 sharp,
               1 maximally blurred; a ratio of variations after re-blurring, so it is
               normalised by the image's own content.
  noise_immerkaer  Immerkaer (1996), CVIU 64:300-302, doi 10.1006/cviu.1996.0060:
               noise SD from the response to a Laplacian-difference mask, which
               cancels second-order image structure. Applied at the texture scale
               (after low-pass and decimation by the texture correlation length) so
               that it responds to band-limited noise.
  bandpass_contrast  SD of the 3 px to H/8 band of Y over mean(Y) (v2: replaces RMS
               contrast, which texture noise and shading also raised).
  lowfreq_ratio  variance of the H/8 low-pass over the band-pass variance (v2:
               replaces low-frequency variance, which contrast compression also moved).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve, gaussian_filter, uniform_filter1d


def luminance(img):
    x = img.astype(np.float64) / 255.0
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def blur_crete(img):
    F = luminance(img)
    Bv = uniform_filter1d(F, 9, axis=0, mode="reflect")
    Bh = uniform_filter1d(F, 9, axis=1, mode="reflect")
    dFv = np.abs(np.diff(F, axis=0))[:, 1:-1]
    dFh = np.abs(np.diff(F, axis=1))[1:-1, :]
    dBv = np.abs(np.diff(Bv, axis=0))[:, 1:-1]
    dBh = np.abs(np.diff(Bh, axis=1))[1:-1, :]
    Vv = np.maximum(0, dFv - dBv)
    Vh = np.maximum(0, dFh - dBh)
    sFv, sFh = dFv.sum(), dFh.sum()
    if sFv == 0 or sFh == 0:
        return 1.0
    bv = (sFv - Vv.sum()) / sFv
    bh = (sFh - Vh.sum()) / sFh
    return float(max(bv, bh))


_IMM = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)


def _immerkaer(F):
    h, w = F.shape
    conv = convolve(F, _IMM, mode="reflect")[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) / (6 * (w - 2) * (h - 2)) * np.abs(conv).sum())


def noise_immerkaer(img, scale_px=1.0):
    F = luminance(img)
    if scale_px and scale_px > 1:
        k = max(1, int(round(2 * scale_px)))
        F = gaussian_filter(F, scale_px / 2, mode="reflect")[::k, ::k]
    return _immerkaer(F)


BAND_LO_PX = 6.0      # v3: 4 x the texture-noise correlation sigma (3 px let noise grain leak into the band)


def _bands(Y):
    hi = gaussian_filter(Y, Y.shape[0] / 8, mode="reflect")   # illumination band
    lo = gaussian_filter(Y, BAND_LO_PX, mode="reflect")
    return lo - hi, hi


def bandpass_contrast(img):
    """Contrast of surface structure between the noise grain and the illumination
    field: SD of (Y low-passed at 3 px minus Y low-passed at H/8) over mean(Y)."""
    Y = luminance(img)
    bp, _ = _bands(Y)
    m = Y.mean()
    return float(bp.std() / m) if m > 0 else 0.0


def lowfreq_ratio(img):
    """Illumination non-uniformity: variance of the H/8 low-pass field over the
    band-pass variance. Invariant to linear contrast compression (both scale by f^2)."""
    Y = luminance(img)
    bp, hi = _bands(Y)
    v = bp.var()
    return float(hi.var() / v) if v > 0 else 0.0


STAT_OF = {"B": "blur_crete", "C": "bandpass_contrast", "X": "noise_immerkaer", "I": "lowfreq_ratio"}


def all_stats(img, scale_px):
    return {"blur_crete": blur_crete(img), "bandpass_contrast": bandpass_contrast(img),
            "noise_immerkaer": noise_immerkaer(img, scale_px), "lowfreq_ratio": lowfreq_ratio(img)}
