"""Synthetic SAR-like glacier scene generator with pixel-level ground truth.

Each scene is a single-polarisation SAR intensity image of a glacier surface:

* flow stripes (ogives / medial-moraine-like banding along the flow direction)
* large-scale backscatter texture (FFT low-pass noise)
* bright rock / debris patches and dark melt ponds (the main confusers:
  ponds are as dark as crevasses but blob-shaped, debris is bright and rough)
* crevasses: curved arcs / lines, mostly transverse to flow, rendered as a
  dark trough with a bright rim on one wall (the classic SAR crevasse
  signature), with a pixel-level ground-truth mask of the trough
* multiplicative Gamma speckle with a configurable number of looks

Everything is seeded and synthetic.  No real SAR data is used anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Scene:
    intensity: np.ndarray      # speckled SAR intensity, float64
    clean: np.ndarray          # pre-speckle intensity
    crevasse_mask: np.ndarray  # bool ground truth
    pond_mask: np.ndarray      # bool
    debris_mask: np.ndarray    # bool
    flow_angle: float          # radians
    looks: float
    n_crevasses: int
    seed: int

    @property
    def crevasse_fraction(self) -> float:
        return float(self.crevasse_mask.mean())


def _smooth_noise(rng: np.random.Generator, shape, cutoff: float) -> np.ndarray:
    """Low-pass filtered white noise via FFT, normalised to ~N(0, 1)."""
    noise = rng.standard_normal(shape)
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    filt = np.exp(-(fx ** 2 + fy ** 2) / (2.0 * cutoff ** 2))
    out = np.real(np.fft.ifft2(np.fft.fft2(noise) * filt))
    std = out.std()
    return out / std if std > 0 else out


def _stamp(img_mask: np.ndarray, ys: np.ndarray, xs: np.ndarray, radius: int):
    """Stamp filled disks of `radius` at (ys, xs) into a boolean mask."""
    h, w = img_mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy * dy + dx * dx > radius * radius + 0.5:
                continue
            yy = np.clip(ys + dy, 0, h - 1)
            xx = np.clip(xs + dx, 0, w - 1)
            img_mask[yy, xx] = True


def _ellipse_mask(shape, cy, cx, ry, rx, angle):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    dy, dx = yy - cy, xx - cx
    ca, sa = np.cos(angle), np.sin(angle)
    u = ca * dx + sa * dy
    v = -sa * dx + ca * dy
    return (u / max(rx, 1.0)) ** 2 + (v / max(ry, 1.0)) ** 2 <= 1.0


def _bezier(p0, p1, p2, n):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def generate_scene(seed: int, size: int = 128, looks: float = 4.0) -> Scene:
    rng = np.random.default_rng(seed)
    shape = (size, size)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)

    flow_angle = rng.uniform(0, np.pi)
    ca, sa = np.cos(flow_angle), np.sin(flow_angle)
    along = ca * xx + sa * yy          # coordinate along flow
    across = -sa * xx + ca * yy        # coordinate across flow

    # --- base ice backscatter: flow stripes + gradient + texture ----------
    period = rng.uniform(14.0, 30.0)
    warp = 3.0 * _smooth_noise(rng, shape, 0.02)
    stripes = 0.16 * np.sin(2 * np.pi * (across + warp) / period
                            + rng.uniform(0, 2 * np.pi))
    gradient = 0.15 * (along / size - 0.5)
    texture = 0.13 * _smooth_noise(rng, shape, 0.05)
    fine = 0.05 * _smooth_noise(rng, shape, 0.18)
    clean = 0.62 + stripes + gradient + texture + fine
    clean = np.clip(clean, 0.08, None)

    # --- debris / rock patches (bright, rough) ------------------------------
    debris_mask = np.zeros(shape, dtype=bool)
    for _ in range(rng.integers(2, 6)):
        m = _ellipse_mask(shape, rng.uniform(0, size), rng.uniform(0, size),
                          rng.uniform(5, 16), rng.uniform(8, 26),
                          flow_angle + rng.normal(0, 0.3))
        debris_mask |= m
    rough = 1.0 + 0.35 * np.abs(_smooth_noise(rng, shape, 0.25))
    clean = np.where(debris_mask, clean * rng.uniform(1.25, 1.7) * rough, clean)

    # --- melt ponds (dark blobs: the key confuser) --------------------------
    pond_mask = np.zeros(shape, dtype=bool)
    for _ in range(rng.integers(3, 9)):
        m = _ellipse_mask(shape, rng.uniform(0, size), rng.uniform(0, size),
                          rng.uniform(3, 8), rng.uniform(5, 14),
                          rng.uniform(0, np.pi))
        pond_mask |= m
    pond_mask &= ~debris_mask
    clean = np.where(pond_mask, clean * rng.uniform(0.22, 0.4), clean)

    # --- crevasses: curved dark troughs with a bright rim -------------------
    crevasse_mask = np.zeros(shape, dtype=bool)
    rim_mask = np.zeros(shape, dtype=bool)
    faint_mask = np.zeros(shape, dtype=bool)
    n_crevasses = int(rng.integers(6, 12))
    transverse = flow_angle + np.pi / 2.0
    for _ in range(n_crevasses):
        # Crevasses cluster: pick a centre, orientation near transverse
        # (marginal / transverse crevasses) with occasional splaying arcs.
        cy, cx = rng.uniform(0.08, 0.92) * size, rng.uniform(0.08, 0.92) * size
        angle = transverse + rng.normal(0, 0.38)
        length = rng.uniform(24, 78)
        direction = np.array([np.sin(angle), np.cos(angle)])  # (y, x)
        normal = np.array([direction[1], -direction[0]])
        curvature = rng.normal(0, 0.35) * length
        p0 = np.array([cy, cx]) - direction * length / 2
        p2 = np.array([cy, cx]) + direction * length / 2
        p1 = np.array([cy, cx]) + normal * curvature
        pts = _bezier(p0, p1, p2, int(length * 2.2))
        width = int(rng.choice([0, 0, 1, 1, 1, 2]))
        ys = np.clip(np.round(pts[:, 0]).astype(int), 0, size - 1)
        xs = np.clip(np.round(pts[:, 1]).astype(int), 0, size - 1)
        # Taper the ends: only stamp the middle portion at full width.
        core = np.zeros(shape, dtype=bool)
        _stamp(core, ys, xs, width)
        if rng.random() < 0.25:      # faint / snow-bridged crevasse
            faint_mask |= core
        crevasse_mask |= core
        # Bright rim: offset the centreline to one wall.
        rim_pts = pts + normal * (width + 1.6)
        rys = np.clip(np.round(rim_pts[:, 0]).astype(int), 0, size - 1)
        rxs = np.clip(np.round(rim_pts[:, 1]).astype(int), 0, size - 1)
        rim = np.zeros(shape, dtype=bool)
        _stamp(rim, rys, rxs, 0)
        rim_mask |= rim

    rim_mask &= ~crevasse_mask
    clean = np.where(rim_mask, clean * rng.uniform(1.45, 1.9), clean)
    strong = crevasse_mask & ~faint_mask
    clean = np.where(strong, clean * rng.uniform(0.16, 0.32), clean)
    clean = np.where(faint_mask, clean * rng.uniform(0.45, 0.62), clean)
    pond_mask &= ~crevasse_mask
    debris_mask &= ~crevasse_mask

    # --- multiplicative Gamma speckle ---------------------------------------
    speckle = rng.gamma(shape=looks, scale=1.0 / looks, size=shape)
    intensity = clean * speckle

    return Scene(intensity=intensity, clean=clean,
                 crevasse_mask=crevasse_mask, pond_mask=pond_mask,
                 debris_mask=debris_mask, flow_angle=float(flow_angle),
                 looks=float(looks), n_crevasses=n_crevasses, seed=int(seed))


def generate_dataset(seeds, size: int = 128, looks: float = 4.0):
    return [generate_scene(int(s), size=size, looks=looks) for s in seeds]
