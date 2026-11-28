import numpy as np
import pytest

from vesselkit import vessel_tree_2d, tube_volume_3d, enhance, roc_auc, best_dice_threshold


def test_phantoms_have_vessels():
    img, gt = vessel_tree_2d(size=128, seed=1)
    assert img.shape == gt.shape == (128, 128)
    assert 0.01 < gt.mean() < 0.3
    vol, gt3 = tube_volume_3d(size=32, seed=1)
    assert vol.shape == (32, 32, 32) and gt3.any()


def test_auc_perfect_and_random():
    gt = np.array([0, 0, 1, 1], bool)
    assert roc_auc(np.array([0.1, 0.2, 0.8, 0.9]), gt) == 1.0
    assert roc_auc(np.array([0.5, 0.5, 0.5, 0.5]), gt) == 0.5


@pytest.mark.parametrize("method", ["frangi", "sato", "meijering"])
def test_filters_beat_chance(method):
    img, gt = vessel_tree_2d(size=128, seed=3)
    r = enhance(img, method, sigmas=(1, 2, 3))
    assert r.min() >= 0 and r.max() <= 1
    assert roc_auc(r, gt) > 0.8


def test_best_dice_identity():
    gt = np.zeros((10, 10), bool); gt[3:6, 3:6] = True
    dice, _ = best_dice_threshold(gt.astype(float), gt)
    assert dice == 1.0


def test_unknown_method():
    with pytest.raises(ValueError):
        enhance(np.zeros((8, 8)), "nope")
