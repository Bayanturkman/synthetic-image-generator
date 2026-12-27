"""Verification: is the program itself correct?   python test_project.py"""
import numpy as np

from generator import Settings, generate
from metrics import accuracy, dice, iou
from real_check import measure_noise
from segmentation import METHODS, count_objects


def test_metrics_small_example():
    a = np.array([[1, 1, 0, 0]], bool)      # our mask
    b = np.array([[0, 1, 1, 0]], bool)      # truth
    assert abs(iou(a, b) - 1 / 3) < 1e-9    # 1 common pixel, 3 in total
    assert abs(dice(a, b) - 2 / 4) < 1e-9
    assert abs(accuracy(a, b) - 2 / 4) < 1e-9


def test_same_seed_same_image():
    a = generate(Settings(), np.random.default_rng(1))["image"]
    b = generate(Settings(), np.random.default_rng(1))["image"]
    assert (a == b).all()


def test_noise_level_is_correct():
    for wanted in (10, 20, 30):
        s = Settings(noise=wanted, light=0, occlusion=0, n_shapes=0)
        image = generate(s, np.random.default_rng(2))["image"]
        assert abs(image.std() - wanted) < 1
        assert abs(measure_noise(image) - wanted) < 1.5


def test_hidden_part_is_correct():
    scene = generate(Settings(occlusion=0.2), np.random.default_rng(3))
    hidden = 1 - scene["visible"].sum() / scene["truth"].sum()
    assert 0.2 <= hidden < 0.25


def test_easy_image_is_almost_perfect():
    scene = generate(Settings(noise=0, light=0, occlusion=0), np.random.default_rng(4))
    for segment in METHODS.values():
        mask = segment(scene["image"])
        assert iou(mask, scene["truth"]) > 0.85
        assert count_objects(mask) == scene["count"]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("OK  ", name)
