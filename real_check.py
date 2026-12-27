"""STEP 5 - The link between the two courses, tested on a REAL photo.

1. Image processing measures the noise and the light of the real photo.
2. These numbers become the inputs of the simulation.
3. The simulation predicts which method is best.
4. We test the prediction on the real photo (it has 24 coins).
"""
from pathlib import Path

import cv2
import numpy as np

from generator import Settings, generate
from metrics import iou
from segmentation import METHODS, clean_up, count_objects, estimate_light

PHOTO = Path(__file__).parent / "data" / "coins.png"
REAL_COINS = 24          # counted by eye


def measure_noise(image):
    """Estimate the noise level (Immerkaer method, 1996).

    The filter removes smooth areas, so mostly noise is left.
    """
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    left = cv2.filter2D(image.astype(np.float64), -1, k)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(left).mean() / 6)


def measure_light_drop(image):
    """How much darker is the darkest area than the brightest? (0 to 1)"""
    light = estimate_light(clean_up(image)).astype(np.float64)
    return float(1 - light.min() / light.max())


def find_light_setting(drop, noise, runs=30):
    """Calibration: which `light` value gives images with the same drop?"""
    values = np.linspace(0, 1, 21)
    means = []
    for v in values:
        drops = [measure_light_drop(generate(
            Settings(noise=noise, light=v, occlusion=0),
            np.random.default_rng([7, i]))["image"]) for i in range(runs)]
        means.append(np.mean(drops))
    return float(values[int(np.argmin(np.abs(np.array(means) - drop)))])


def predict(settings, runs=300):
    """Simulated IoU and share of runs with the correct object count."""
    result = {m: {"iou": [], "count_ok": []} for m in METHODS}
    for i in range(runs):
        scene = generate(settings, np.random.default_rng([31, i]))
        for m, segment in METHODS.items():
            mask = segment(scene["image"])
            result[m]["iou"].append(iou(mask, scene["truth"]))
            result[m]["count_ok"].append(count_objects(mask) == scene["count"])
    return {m: {k: float(np.mean(v)) for k, v in r.items()}
            for m, r in result.items()}


def run():
    photo = cv2.imread(str(PHOTO), cv2.IMREAD_GRAYSCALE)
    noise, drop = measure_noise(photo), measure_light_drop(photo)
    light = find_light_setting(drop, noise)
    masks = {m: f(photo) for m, f in METHODS.items()}
    return {"photo": photo, "noise": noise, "drop": drop, "light": light,
            "prediction": predict(Settings(noise=noise, light=light, occlusion=0)),
            "masks": masks,
            "counts": {m: count_objects(k) for m, k in masks.items()}}
