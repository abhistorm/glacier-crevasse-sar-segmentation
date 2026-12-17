"""Multi-scale texture / orientation features for crevasse segmentation.

Crevasses are thin, elongated, oriented dark lines; melt ponds are dark
blobs and debris is bright and rough.  Intensity alone cannot separate
crevasses from ponds, so the feature stack emphasises *shape*:

* speckle-filtered log-intensity at several scales (Lee, median, Gaussian)
* local standard deviation (texture roughness)
* structure-tensor coherence / anisotropy (line-ness vs blob-ness)
* oriented ridge (Gabor-like second-derivative) responses at 4 orientations
  and 2 scales -- a dark-line detector, strongest across a crevasse trough
* black-hat response and local-mean contrast (dark thin structures)
* Laplacian and bright-rim proximity (dilation minus image)
"""
from __future__ import annotations

import numpy as np

from . import filters

FEATURE_NAMES = [
    "log_lee", "log_median", "log_gauss1", "log_gauss2p5",
    "local_std5", "local_std9", "grad_mag", "coherence",
    "tensor_anisotropy", "ridge_0", "ridge_45", "ridge_90", "ridge_135",
    "ridge_max_s1", "ridge_max_s2", "blackhat5", "mean_contrast9",
    "laplacian", "rim_response",
]


def ridge_kernel(theta: float, sigma: float, elongation: float = 2.6) -> np.ndarray:
    """Oriented dark-line (ridge) kernel: negative second derivative across
    the line, elongated Gaussian along it.  Positive response on a dark
    trough whose long axis is at angle `theta` (radians, image coords)."""
    radius = int(np.ceil(3.0 * sigma * elongation))
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float64)
    # u = across the line, v = along the line
    u = -np.sin(theta) * xx + np.cos(theta) * yy
    v = np.cos(theta) * xx + np.sin(theta) * yy
    sigma_v = sigma * elongation
    gauss = np.exp(-(u ** 2) / (2 * sigma ** 2) - (v ** 2) / (2 * sigma_v ** 2))
    kernel = (u ** 2 / sigma ** 4 - 1.0 / sigma ** 2) * gauss
    # Second-derivative kernel: negative centre, positive flanks, so a
    # dark trough on a brighter background gives a positive response.
    kernel -= kernel.mean()
    norm = np.sqrt((kernel ** 2).sum())
    return kernel / norm if norm > 0 else kernel


def structure_tensor(img: np.ndarray, sigma: float = 1.6):
    """Return (coherence, anisotropy, orientation) of the structure tensor."""
    gx, gy = filters.sobel_gradients(img)
    jxx = filters.gaussian_blur(gx * gx, sigma)
    jyy = filters.gaussian_blur(gy * gy, sigma)
    jxy = filters.gaussian_blur(gx * gy, sigma)
    trace = jxx + jyy
    diff = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy ** 2, 0.0))
    lam1 = 0.5 * (trace + diff)
    lam2 = 0.5 * (trace - diff)
    coherence = diff / np.maximum(trace, 1e-12)          # 1 = pure line/edge
    anisotropy = np.sqrt(np.maximum(lam1, 0.0)) - np.sqrt(np.maximum(lam2, 0.0))
    orientation = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    return coherence, anisotropy, orientation


def extract_features(intensity: np.ndarray, looks: float = 4.0) -> np.ndarray:
    """Return an (H, W, F) float64 feature stack for one SAR scene."""
    intensity = np.asarray(intensity, dtype=np.float64)
    lee = filters.lee_filter(intensity, size=5, looks=looks)
    log_lee = np.log(np.maximum(lee, 1e-6))
    log_med = np.log(np.maximum(filters.median_filter(intensity, 3), 1e-6))
    log_g1 = filters.gaussian_blur(log_lee, 1.0)
    log_g25 = filters.gaussian_blur(log_lee, 2.5)

    _, std5 = filters.local_mean_std(log_lee, 5)
    mean9, std9 = filters.local_mean_std(log_lee, 9)

    gx, gy = filters.sobel_gradients(log_g1)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    coherence, anisotropy, _ = structure_tensor(log_g1)

    thetas = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    ridge_s1 = [filters.convolve2d(log_g1, ridge_kernel(t, 1.1)) for t in thetas]
    ridge_s2 = [filters.convolve2d(log_g1, ridge_kernel(t, 1.9)) for t in thetas]
    ridge_max_s1 = np.max(np.stack(ridge_s1), axis=0)
    ridge_max_s2 = np.max(np.stack(ridge_s2), axis=0)

    blackhat = filters.blackhat(log_lee, size=5)
    mean_contrast = mean9 - log_lee                     # dark vs surroundings
    lap = filters.laplacian(log_g1)
    rim = filters.grey_dilate(log_lee, 3) - log_lee     # bright wall nearby

    stack = [log_lee, log_med, log_g1, log_g25, std5, std9, grad_mag,
             coherence, anisotropy, *ridge_s1, ridge_max_s1, ridge_max_s2,
             blackhat, mean_contrast, lap, rim]
    assert len(stack) == len(FEATURE_NAMES), (len(stack), len(FEATURE_NAMES))
    return np.stack(stack, axis=-1)


def sample_pixels(features: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
                  n_pos: int, n_neg: int):
    """Balanced-ish pixel sampling from one scene for classifier training."""
    flat_f = features.reshape(-1, features.shape[-1])
    flat_m = mask.reshape(-1)
    pos_idx = np.flatnonzero(flat_m)
    neg_idx = np.flatnonzero(~flat_m)
    pos_sel = rng.choice(pos_idx, size=min(n_pos, len(pos_idx)),
                          replace=len(pos_idx) < n_pos)
    neg_sel = rng.choice(neg_idx, size=min(n_neg, len(neg_idx)), replace=False)
    idx = np.concatenate([pos_sel, neg_sel])
    rng.shuffle(idx)
    return flat_f[idx], flat_m[idx].astype(np.float64)
