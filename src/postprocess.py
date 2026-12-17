"""Morphological post-processing, connected components and thinning.

All implemented manually: binary erosion/dilation/opening/closing,
union-find component labelling with small-component removal, and
Zhang-Suen skeletonisation for crevasse-length estimation.
"""
from __future__ import annotations

import numpy as np


def _shift(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift a boolean mask with False padding (no wraparound)."""
    h, w = mask.shape
    out = np.zeros_like(mask)
    y_src = slice(max(0, -dy), h - max(0, dy))
    y_dst = slice(max(0, dy), h - max(0, -dy))
    x_src = slice(max(0, -dx), w - max(0, dx))
    x_dst = slice(max(0, dx), w - max(0, -dx))
    out[y_dst, x_dst] = mask[y_src, x_src]
    return out


_NEIGHBOURS_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
                 (0, 1), (1, -1), (1, 0), (1, 1)]


def binary_erode(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    for dy, dx in _NEIGHBOURS_8:
        out &= _shift(mask, dy, dx)
    return out


def binary_dilate(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    for dy, dx in _NEIGHBOURS_8:
        out |= _shift(mask, dy, dx)
    return out


def binary_opening(mask: np.ndarray) -> np.ndarray:
    return binary_dilate(binary_erode(mask))


def binary_closing(mask: np.ndarray) -> np.ndarray:
    return binary_erode(binary_dilate(mask))


def label_components(mask: np.ndarray):
    """8-connected component labelling via union-find.

    Returns (labels int32 array with 0 = background, list of component sizes).
    """
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent: list[int] = [0]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    next_label = 0
    for y in range(h):
        row = mask[y]
        for x in range(w):
            if not row[x]:
                continue
            neighbours = []
            for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and labels[ny, nx] > 0:
                    neighbours.append(int(labels[ny, nx]))
            if not neighbours:
                next_label += 1
                parent.append(next_label)
                labels[y, x] = next_label
            else:
                labels[y, x] = min(neighbours)
                for nb in neighbours:
                    union(int(labels[y, x]), nb)

    # Resolve roots and compact ids.
    root_to_id: dict[int, int] = {}
    sizes: list[int] = []
    flat = labels.reshape(-1)
    for i in range(len(flat)):
        lab = int(flat[i])
        if lab == 0:
            continue
        root = find(lab)
        if root not in root_to_id:
            root_to_id[root] = len(sizes) + 1
            sizes.append(0)
        cid = root_to_id[root]
        flat[i] = cid
        sizes[cid - 1] += 1
    return labels, sizes


def remove_small_components(mask: np.ndarray, min_size: int = 12) -> np.ndarray:
    labels, sizes = label_components(mask)
    keep = np.zeros(len(sizes) + 1, dtype=bool)
    for i, size in enumerate(sizes, start=1):
        keep[i] = size >= min_size
    return keep[labels]


def clean_prediction(mask: np.ndarray, min_size: int = 12) -> np.ndarray:
    """Drop speckle-sized blobs, keeping thin crevasse lines intact.

    Note: morphological closing was evaluated and *hurt* Dice on validation
    scenes (it widens 1-3 px troughs), so the shipped cleanup is
    small-component removal only.  Opening/closing remain available above.
    """
    return remove_small_components(mask, min_size=min_size)


def zhang_suen_thinning(mask: np.ndarray, max_iter: int = 200) -> np.ndarray:
    """Zhang-Suen skeletonisation; skeleton pixel count ~ crevasse length."""
    img = mask.astype(np.uint8).copy()
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            p = np.pad(img, 1)
            p2 = p[:-2, 1:-1]; p3 = p[:-2, 2:]; p4 = p[1:-1, 2:]
            p5 = p[2:, 2:]; p6 = p[2:, 1:-1]; p7 = p[2:, :-2]
            p8 = p[1:-1, :-2]; p9 = p[:-2, :-2]
            neighbours = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            transitions = np.zeros_like(img)
            for a, b in zip(seq[:-1], seq[1:]):
                transitions += ((a == 0) & (b == 1)).astype(np.uint8)
            if step == 0:
                cond = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            remove = (img == 1) & (neighbours >= 2) & (neighbours <= 6) \
                & (transitions == 1) & cond
            if np.any(remove):
                changed = True
                img[remove] = 0
        if not changed:
            break
    return img.astype(bool)


def estimate_length_px(mask: np.ndarray) -> int:
    return int(zhang_suen_thinning(mask).sum())
