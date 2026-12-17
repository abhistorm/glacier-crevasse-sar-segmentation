"""Otsu threshold baseline: dark pixels in speckle-filtered log-intensity.

This is the classic first thing anyone tries on SAR imagery.  It has no
notion of shape, so melt ponds (dark blobs) become false positives and
faint / snow-bridged crevasses are missed -- exactly what the feature +
MLP pipeline is meant to fix.
"""
from __future__ import annotations

import numpy as np

from . import filters
from .postprocess import clean_prediction


def otsu_threshold(values: np.ndarray, n_bins: int = 256) -> float:
    """Otsu's method: threshold maximising between-class variance."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return lo
    hist, edges = np.histogram(values, bins=n_bins, range=(lo, hi))
    hist = hist.astype(np.float64)
    centres = 0.5 * (edges[:-1] + edges[1:])
    weight_bg = np.cumsum(hist)
    weight_fg = np.cumsum(hist[::-1])[::-1]
    mean_bg = np.cumsum(hist * centres) / np.maximum(weight_bg, 1e-12)
    mean_fg = (np.cumsum((hist * centres)[::-1])[::-1]
               / np.maximum(weight_fg, 1e-12))
    between = weight_bg[:-1] * weight_fg[1:] * (mean_bg[:-1] - mean_fg[1:]) ** 2
    return float(centres[:-1][int(np.argmax(between))])


def otsu_segment(intensity: np.ndarray, looks: float = 4.0,
                 postprocess: bool = True) -> np.ndarray:
    """Segment dark structures: Lee-filter, log, Otsu, keep the dark class."""
    lee = filters.lee_filter(intensity, size=5, looks=looks)
    log_img = np.log(np.maximum(lee, 1e-6))
    threshold = otsu_threshold(log_img)
    mask = log_img <= threshold
    if postprocess:
        mask = clean_prediction(mask, min_size=12)
    return mask
