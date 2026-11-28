"""Synthetic angiography-like phantoms with exact ground truth."""
import numpy as np
from scipy import ndimage as ndi


def _draw_branch(mask, start, angle, length, radius, depth, rng):
    """Recursively draw a branching vessel into `mask` (2D boolean array)."""
    h, w = mask.shape
    yy, xx = np.ogrid[:h, :w]
    y, x = start
    steps = int(length)
    for _ in range(steps):
        angle += rng.normal(0, 0.02)            # slight tortuosity
        y += np.sin(angle)
        x += np.cos(angle)
        if not (0 <= y < h and 0 <= x < w):
            return
        mask |= (yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2
    if depth > 0 and radius > 1.0:
        for sign in (-1, 1):
            _draw_branch(mask, (y, x), angle + sign * rng.uniform(0.35, 0.8),
                         length * rng.uniform(0.55, 0.8), radius * 0.72,
                         depth - 1, rng)


def vessel_tree_2d(size=256, depth=4, noise=0.08, seed=0):
    """Return (image, ground_truth) for a 2D branching vessel tree.

    The image mimics a contrast-enhanced angiogram: bright vessels on a
    smooth inhomogeneous background, blurred and corrupted by Gaussian noise.
    """
    rng = np.random.default_rng(seed)
    gt = np.zeros((size, size), dtype=bool)
    _draw_branch(gt, (size - 5, size / 2), -np.pi / 2, size * 0.3, 4.0, depth, rng)
    yy, xx = np.mgrid[:size, :size] / size
    background = 0.25 + 0.15 * np.sin(3 * xx) * np.cos(2 * yy)
    img = background + 0.6 * ndi.gaussian_filter(gt.astype(float), 1.0)
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 1).astype(np.float32), gt


def tube_volume_3d(size=64, noise=0.08, seed=0):
    """Return (volume, ground_truth) with a few tubes of different radii in 3D."""
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.mgrid[:size, :size, :size].astype(float)
    gt = np.zeros((size,) * 3, dtype=bool)
    c = size / 2
    # helix-like main vessel along z
    cy = c + 10 * np.sin(zz / 9)
    cx = c + 10 * np.cos(zz / 9)
    gt |= (yy - cy) ** 2 + (xx - cx) ** 2 <= 3.5 ** 2
    # two straight thinner vessels
    gt |= (zz - c / 2) ** 2 + (yy - c / 1.5) ** 2 <= 2.0 ** 2
    gt |= (zz - 1.5 * c) ** 2 + (xx - c / 2) ** 2 <= 1.5 ** 2
    vol = 0.2 + 0.6 * ndi.gaussian_filter(gt.astype(float), 0.8)
    vol += rng.normal(0, noise, vol.shape)
    return np.clip(vol, 0, 1).astype(np.float32), gt
