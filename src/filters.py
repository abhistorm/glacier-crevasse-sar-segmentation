"""Image filtering primitives implemented from scratch in NumPy.

No OpenCV / SciPy: convolution, box/Gaussian smoothing, median and Lee
speckle filtering, gradients and grey-scale morphology are all hand-built.
"""
from __future__ import annotations

import numpy as np


def pad_reflect(img: np.ndarray, pad: int) -> np.ndarray:
    if pad == 0:
        return img.copy()
    return np.pad(img, pad, mode="reflect")


def convolve2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Direct 2-D convolution (kernel flipped), reflect padding."""
    img = np.asarray(img, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = pad_reflect(img, max(ph, pw))
    # Crop the padded image to exactly what the kernel needs per axis.
    padded = padded[max(ph, pw) - ph: max(ph, pw) - ph + img.shape[0] + 2 * ph,
                    max(ph, pw) - pw: max(ph, pw) - pw + img.shape[1] + 2 * pw]
    if kh * kw > 81:
        # FFT path for large kernels (oriented ridge filters): linear
        # convolution of the reflect-padded image, cropped to "same".
        shape = (padded.shape[0] + kh - 1, padded.shape[1] + kw - 1)
        full = np.fft.irfft2(np.fft.rfft2(padded, shape)
                             * np.fft.rfft2(kernel, shape), shape)
        return full[kh - 1:kh - 1 + img.shape[0], kw - 1:kw - 1 + img.shape[1]]
    flipped = kernel[::-1, ::-1]
    out = np.zeros_like(img)
    for i in range(kh):
        for j in range(kw):
            out += flipped[i, j] * padded[i:i + img.shape[0], j:j + img.shape[1]]
    return out


def box_filter(img: np.ndarray, size: int) -> np.ndarray:
    """Mean filter via an integral image (summed-area table)."""
    if size % 2 == 0:
        raise ValueError("size must be odd")
    r = size // 2
    padded = pad_reflect(np.asarray(img, dtype=np.float64), r)
    integral = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1))
    integral[1:, 1:] = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    h, w = img.shape
    total = (integral[size:size + h, size:size + w]
             - integral[0:h, size:size + w]
             - integral[size:size + h, 0:w]
             + integral[0:h, 0:w])
    return total / float(size * size)


def local_mean_std(img: np.ndarray, size: int):
    mean = box_filter(img, size)
    mean_sq = box_filter(img * img, size)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    return mean, np.sqrt(var)


def gaussian_kernel(sigma: float, radius: int | None = None) -> np.ndarray:
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if radius is None:
        radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur."""
    k = gaussian_kernel(sigma)
    tmp = convolve2d(img, k.reshape(1, -1))
    return convolve2d(tmp, k.reshape(-1, 1))


def median_filter(img: np.ndarray, size: int = 3) -> np.ndarray:
    if size % 2 == 0:
        raise ValueError("size must be odd")
    r = size // 2
    padded = pad_reflect(np.asarray(img, dtype=np.float64), r)
    h, w = img.shape
    windows = np.stack([padded[i:i + h, j:j + w]
                        for i in range(size) for j in range(size)], axis=0)
    return np.median(windows, axis=0)


def lee_filter(img: np.ndarray, size: int = 5, looks: float = 4.0) -> np.ndarray:
    """Lee speckle filter for multiplicative SAR speckle.

    out = mean + k * (img - mean),  k = 1 - Cu^2 / Ci^2  (clipped to [0, 1])
    where Cu^2 = 1/looks is the noise coefficient of variation squared and
    Ci is the local coefficient of variation.  Homogeneous areas (Ci ~ Cu)
    are smoothed toward the local mean; edges/texture (Ci >> Cu) are kept.
    """
    img = np.asarray(img, dtype=np.float64)
    mean, std = local_mean_std(img, size)
    ci2 = (std / np.maximum(mean, 1e-9)) ** 2
    cu2 = 1.0 / float(looks)
    k = np.clip(1.0 - cu2 / np.maximum(ci2, 1e-12), 0.0, 1.0)
    return mean + k * (img - mean)


def sobel_gradients(img: np.ndarray):
    kx = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
    gy = convolve2d(img, kx.T)
    gx = convolve2d(img, kx)
    return gx, gy


def laplacian(img: np.ndarray) -> np.ndarray:
    kernel = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    return convolve2d(img, kernel)


def grey_erode(img: np.ndarray, size: int = 3) -> np.ndarray:
    r = size // 2
    padded = pad_reflect(np.asarray(img, dtype=np.float64), r)
    h, w = img.shape
    return np.min(np.stack([padded[i:i + h, j:j + w]
                            for i in range(size) for j in range(size)]), axis=0)


def grey_dilate(img: np.ndarray, size: int = 3) -> np.ndarray:
    r = size // 2
    padded = pad_reflect(np.asarray(img, dtype=np.float64), r)
    h, w = img.shape
    return np.max(np.stack([padded[i:i + h, j:j + w]
                            for i in range(size) for j in range(size)]), axis=0)


def grey_opening(img: np.ndarray, size: int = 3) -> np.ndarray:
    return grey_dilate(grey_erode(img, size), size)


def grey_closing(img: np.ndarray, size: int = 3) -> np.ndarray:
    return grey_erode(grey_dilate(img, size), size)


def blackhat(img: np.ndarray, size: int = 5) -> np.ndarray:
    """Closing minus image: responds to dark features smaller than `size`."""
    return grey_closing(img, size) - img
