"""
Perturbation families for the degradation study (PRESPEC section 2).

All functions take and return an RGB uint8 array (H, W, 3). Dose 0 is handled by
the caller: it returns the original array untouched and never enters a transform.
Stochastic families take an explicit integer seed (fixed per image in the study).

Families:
  B  blur          Gaussian kernel on all channels, sigma in pixels
  C  contrast      CIELAB L* compressed linearly toward the image mean of L*, factor f < 1
  X  texture noise spatially correlated Gaussian noise added to L*, amplitude in L* units
  I  illumination  smooth multiplicative shading field, strength g
  R  resolution    downsample by scale s (area), upsample back (bilinear)
  N1 chroma        rotation of the a*b* plane by angle (degrees), L* held fixed
  N2 jpeg          encode and decode at quality q
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage import color

def _to_float(img):
    return img.astype(np.float64) / 255.0


def _to_uint8(x):
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def blur(img, sigma):
    x = _to_float(img)
    y = np.stack([gaussian_filter(x[..., c], sigma, mode="reflect") for c in range(3)], -1)
    return _to_uint8(y)


def contrast(img, f):
    lab = color.rgb2lab(_to_float(img))
    m = lab[..., 0].mean()
    lab[..., 0] = m + (lab[..., 0] - m) * f
    return _to_uint8(color.lab2rgb(lab))


def texture_noise(img, amp, sigma_px, seed):
    rng = np.random.default_rng(seed)
    n = gaussian_filter(rng.standard_normal(img.shape[:2]), sigma_px, mode="wrap")
    n = n / n.std()
    lab = color.rgb2lab(_to_float(img))
    lab[..., 0] = np.clip(lab[..., 0] + amp * n, 0, 100)
    return _to_uint8(color.lab2rgb(lab))


def illumination(img, g, seed):
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    u = (xx / (w - 1)) * 2 - 1
    v = (yy / (h - 1)) * 2 - 1
    # ramp aligned with the image's own low-frequency luminance gradient, so the
    # added shading adds to existing non-uniformity rather than cancelling it
    Y = _to_float(img) @ np.array([0.299, 0.587, 0.114])
    L = gaussian_filter(Y, h / 8, mode="reflect")
    gy, gx = np.gradient(L)
    th = np.arctan2(gy.mean(), gx.mean())
    if not np.isfinite(th) or (gx.mean() == 0 and gy.mean() == 0):
        th = rng.uniform(0, 2 * np.pi)
    d = u * np.cos(th) + v * np.sin(th)
    field = d + 0.5 * (d ** 2 - (d ** 2).mean())  # plus a gentle quadratic term
    field = field / np.abs(field).max()
    s = 1.0 + g * field
    return _to_uint8(_to_float(img) * s[..., None])


def resolution(img, s):
    h, w = img.shape[:2]
    small = Image.fromarray(img).resize((max(1, round(w * s)), max(1, round(h * s))), Image.BOX)
    return np.asarray(small.resize((w, h), Image.BILINEAR))


def chroma_rotation(img, angle_deg):
    lab = color.rgb2lab(_to_float(img))
    a, b = lab[..., 1].copy(), lab[..., 2].copy()
    t = np.deg2rad(angle_deg)
    lab[..., 1] = a * np.cos(t) - b * np.sin(t)
    lab[..., 2] = a * np.sin(t) + b * np.cos(t)
    return _to_uint8(color.lab2rgb(lab))


def jpeg(img, q, subsampling=2):
    """subsampling=2 is PIL's default 4:2:0 chroma subsampling, as in common camera
    and inspection pipelines (the study's setting). subsampling=0 (4:4:4) is used
    only by the unit test of the code path."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(q), subsampling=subsampling)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def apply(family, img, dose, seed=0, sigma_px=None):
    """Dose 0 returns the original array untouched (PRESPEC 1.4)."""
    if dose is None:
        return img
    if family == "B":
        return blur(img, dose)
    if family == "C":
        return contrast(img, dose)
    if family == "X":
        return texture_noise(img, dose, sigma_px, seed)
    if family == "I":
        return illumination(img, dose, seed)
    if family == "R":
        return resolution(img, dose)
    if family == "N1":
        return chroma_rotation(img, dose)
    if family == "N2":
        return jpeg(img, dose)
    raise ValueError(family)


def chroma_l_change(img, angle_deg):
    """Mean and max |change in L*| caused by an N1 dose after gamut clipping and
    uint8 rounding (PRESPEC 2: images with mean |dL*| > 0.5 are listed)."""
    out = chroma_rotation(img, angle_deg)
    l0 = color.rgb2lab(_to_float(img))[..., 0]
    l1 = color.rgb2lab(_to_float(out))[..., 0]
    d = np.abs(l1 - l0)
    return {"mean_abs_dL": float(d.mean()), "max_abs_dL": float(d.max())}
