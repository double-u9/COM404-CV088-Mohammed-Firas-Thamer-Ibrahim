"""Hand-crafted LBP and RGB histogram features for PathMNIST."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from PIL import Image

LBP_POINTS = 8
LBP_RADIUS = 1.0
LBP_BINS = LBP_POINTS + 2
COLOR_BINS_PER_CHANNEL = 16
COLOR_BINS = 3 * COLOR_BINS_PER_CHANNEL
DESCRIPTOR_SIZE = LBP_BINS + COLOR_BINS


def as_rgb_array(image: np.ndarray | Image.Image) -> np.ndarray:
    """Return a validated uint8 RGB image."""
    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"))
    else:
        array = np.asarray(image)
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Each image must have shape (height, width, 3) or be grayscale.")
    if array.shape[0] < 3 or array.shape[1] < 3:
        raise ValueError("Images must be at least 3 by 3 pixels for radius-1 LBP.")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("Image pixels must be numeric.")
    if array.dtype != np.uint8:
        if array.size and array.min() >= 0 and array.max() <= 1:
            array = array * 255.0
        array = np.clip(np.rint(array), 0, 255).astype(np.uint8)
    return array


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB values to intensity with the standard weighted sum."""
    rgb = as_rgb_array(rgb).astype(np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def lbp_riu2_codes(
    gray: np.ndarray,
    points: int = LBP_POINTS,
    radius: float = LBP_RADIUS,
) -> np.ndarray:
    """Compute circular LBP^riu2 codes using bilinear sampling.

    For a uniform pattern (at most two circular 0/1 transitions), the code is
    its number of one-bits. Every non-uniform pattern maps to ``points + 1``.
    The one-pixel border is omitted because a full radius-1 neighbourhood is
    unavailable there.
    """
    gray = np.asarray(gray, dtype=np.float32)
    if gray.ndim != 2:
        raise ValueError("gray must be a two-dimensional image.")
    if points < 1 or radius <= 0:
        raise ValueError("points and radius must be positive.")
    height, width = gray.shape
    if height < 3 or width < 3:
        raise ValueError("gray must be at least 3 by 3 pixels.")

    rows, cols = np.mgrid[1 : height - 1, 1 : width - 1].astype(np.float32)
    center = gray[1:-1, 1:-1]
    bits = np.empty((points, height - 2, width - 2), dtype=np.uint8)

    for p in range(points):
        angle = (2.0 * np.pi * p) / points
        sample_x = cols + radius * np.cos(angle)
        sample_y = rows - radius * np.sin(angle)
        x0 = np.floor(sample_x).astype(np.intp)
        y0 = np.floor(sample_y).astype(np.intp)
        x1 = np.minimum(x0 + 1, width - 1)
        y1 = np.minimum(y0 + 1, height - 1)
        dx = sample_x - x0
        dy = sample_y - y0
        top = gray[y0, x0] * (1.0 - dx) + gray[y0, x1] * dx
        bottom = gray[y1, x0] * (1.0 - dx) + gray[y1, x1] * dx
        neighbor = top * (1.0 - dy) + bottom * dy
        # The tiny tolerance only absorbs floating-point interpolation error
        # when a mathematically equal neighbour is represented a few ULPs low.
        bits[p] = neighbor >= (center - 1e-5)

    transitions = np.count_nonzero(bits != np.roll(bits, 1, axis=0), axis=0)
    ones = bits.sum(axis=0)
    codes = np.where(transitions <= 2, ones, points + 1)
    return codes.astype(np.uint8)


def lbp_histogram(image: np.ndarray | Image.Image) -> np.ndarray:
    """Return the normalized 10-bin LBP^riu2_(8,1) histogram."""
    gray = rgb_to_gray(as_rgb_array(image))
    codes = lbp_riu2_codes(gray)
    histogram = np.bincount(codes.ravel(), minlength=LBP_BINS).astype(np.float32)
    total = histogram.sum()
    if total == 0:
        raise ValueError("LBP produced no valid pixels.")
    return histogram / total


def rgb_histogram(image: np.ndarray | Image.Image) -> np.ndarray:
    """Return three independently normalized 16-bin RGB histograms."""
    rgb = as_rgb_array(image)
    histograms = [
        np.histogram(channel, bins=COLOR_BINS_PER_CHANNEL, range=(0, 256))[0]
        for channel in np.moveaxis(rgb, 2, 0)
    ]
    normalized = [hist.astype(np.float32) / rgb.shape[0] / rgb.shape[1] for hist in histograms]
    return np.concatenate(normalized).astype(np.float32)


def extract_descriptor(image: np.ndarray | Image.Image) -> np.ndarray:
    """Build the 58-D descriptor: LBP histogram followed by RGB histograms."""
    descriptor = np.concatenate((lbp_histogram(image), rgb_histogram(image)))
    if descriptor.shape != (DESCRIPTOR_SIZE,):
        raise RuntimeError(f"Unexpected descriptor shape: {descriptor.shape}")
    return descriptor.astype(np.float32)


def extract_descriptors(images: Iterable[np.ndarray], report_every: int = 1000) -> np.ndarray:
    """Extract one descriptor per image, with optional progress messages."""
    features: list[np.ndarray] = []
    for index, image in enumerate(images, start=1):
        features.append(extract_descriptor(image))
        if report_every > 0 and index % report_every == 0:
            print(f"  extracted descriptors: {index}")
    if not features:
        raise ValueError("At least one image is required.")
    return np.stack(features)
