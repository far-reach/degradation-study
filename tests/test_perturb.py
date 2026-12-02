import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import estimators as E  # noqa: E402
import perturb as P  # noqa: E402


def synth(seed=0):
    rng = np.random.default_rng(seed)
    h = w = 128
    base = 0.5 + 0.15 * rng.standard_normal((h, w))
    base = np.clip(base, 0, 1)
    base[60:64, 10:118] = 0.1  # a dark "crack"
    img = np.stack([base, base * 0.9, base * 0.8], -1)
    return P._to_uint8(img)


def test_dose_zero_returns_original_object():
    img = synth()
    for fam in ["B", "C", "X", "I", "R", "N1", "N2"]:
        assert P.apply(fam, img, None) is img


def test_blur_statistic_monotonic():
    img = synth()
    v = [E.blur_crete(P.blur(img, s)) for s in [0.5, 1, 2, 4]]
    assert all(a < b for a, b in zip(v, v[1:]))


def test_contrast_statistic_monotonic():
    img = synth()
    v = [E.bandpass_contrast(P.contrast(img, f)) for f in [0.9, 0.6, 0.4, 0.2]]
    assert all(a > b for a, b in zip(v, v[1:]))


def test_noise_statistic_monotonic():
    img = synth()
    v = [E.noise_immerkaer(P.texture_noise(img, a, 2.0, 1), 2.0) for a in [2, 5, 10, 20]]
    assert all(a < b for a, b in zip(v, v[1:]))


def test_illumination_statistic_monotonic():
    img = synth()
    v = [E.lowfreq_ratio(P.illumination(img, g, 3)) for g in [0.1, 0.3, 0.5, 0.7]]
    assert all(a < b for a, b in zip(v, v[1:]))


def test_chroma_rotation_keeps_luminance():
    img = synth()
    d = P.chroma_l_change(img, 90)
    assert d["mean_abs_dL"] < 0.5


def test_chroma_rotation_zero_angle_round_trip_small():
    img = synth()
    out = P.chroma_rotation(img, 0)
    assert np.abs(out.astype(int) - img.astype(int)).max() <= 1


def test_jpeg_q100_444_close_to_input():
    img = synth()
    out = P.jpeg(img, 100, subsampling=0)
    assert np.abs(out.astype(int) - img.astype(int)).mean() < 1.0


def test_stochastic_families_deterministic_given_seed():
    img = synth()
    assert np.array_equal(P.texture_noise(img, 5, 2.0, 7), P.texture_noise(img, 5, 2.0, 7))
    assert np.array_equal(P.illumination(img, 0.4, 7), P.illumination(img, 0.4, 7))


def test_resolution_keeps_shape():
    img = synth()
    assert P.resolution(img, 0.25).shape == img.shape


def test_jpeg_420_study_path_changes_mostly_chroma():
    # the study's N2 setting (4:2:0): at q 100 luminance barely moves while chroma does
    img = synth()
    out = P.jpeg(img, 100)  # default subsampling = 2 (4:2:0)
    dY = np.abs(E.luminance(out) - E.luminance(img)).mean() * 255
    dRGB = np.abs(out.astype(int) - img.astype(int)).mean()
    assert dY < 0.5
    assert dY < dRGB / 3
