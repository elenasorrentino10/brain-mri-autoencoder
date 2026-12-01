import numpy as np
import pytest

from brainrecon import metrics


@pytest.fixture
def images():
    return np.random.default_rng(0).random((6, 8, 8, 3)).astype(np.float32)


def test_perfect_reconstruction(images):
    r = metrics.report(images, images)
    assert r["mse"] == 0 and r["psnr"] == float("inf")
    assert r["ssim"] == pytest.approx(1.0)
    assert r["identification"] == 1.0


def test_identification_is_chance_for_shuffled(images):
    assert metrics.identification_accuracy(images, images[::-1]) < 0.5


def test_identification_ignores_same_stimulus_pairs(images):
    true = np.concatenate([images[:2], images[:2]])
    labels = ["a", "b", "a", "b"]
    assert metrics.identification_accuracy(true, true, labels) == 1.0


def test_psnr_known_value():
    a = np.zeros((1, 2, 2, 3))
    b = np.full((1, 2, 2, 3), 0.1)
    assert metrics.psnr(a, b) == pytest.approx(20.0)
