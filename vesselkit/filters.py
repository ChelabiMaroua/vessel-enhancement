"""Thin wrappers around multiscale Hessian vesselness filters."""
import numpy as np
from skimage import filters as skf

FILTERS = {
    "frangi": skf.frangi,
    "sato": skf.sato,
    "meijering": skf.meijering,
}


def enhance(image, method="frangi", sigmas=(1, 2, 3, 4), bright_vessels=True):
    """Enhance tubular structures and return a response normalised to [0, 1].

    Works for 2D images and 3D volumes. `bright_vessels=True` matches
    contrast-enhanced CTA/angiography (vessels brighter than background).
    """
    if method not in FILTERS:
        raise ValueError(f"unknown method {method!r}, choose from {sorted(FILTERS)}")
    response = FILTERS[method](image, sigmas=sigmas, black_ridges=not bright_vessels)
    response = response - response.min()
    peak = response.max()
    return (response / peak if peak > 0 else response).astype(np.float32)
