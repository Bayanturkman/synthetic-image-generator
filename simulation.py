"""STEP 4 - Modeling & Simulation: the Monte Carlo experiment.

Monte Carlo = repeat a random experiment many times and study the results.
One run = random settings -> one image -> 3 methods -> scores.
All methods see the SAME image in each run, so the comparison is fair.
"""
import numpy as np

from generator import Settings, generate
from metrics import METRICS, iou
from segmentation import METHODS

GOOD = 0.80    # a run is a "success" when IoU is at least 0.80

# Range of each random input (uniform distribution)
RANGES = {"noise": (0, 60), "light": (0, 0.8), "occlusion": (0, 0.3)}


def random_settings(rng):
    values = {name: rng.uniform(*r) for name, r in RANGES.items()}
    return Settings(n_shapes=int(rng.integers(3, 9)), **values)


def monte_carlo(runs, seed=19, fixed=None):
    """Repeat the experiment. `fixed` gives settings that must not be random.

    Returns scores[method][metric] = array with one number per run,
    and the list of settings that were used.
    """
    scores = {m: {k: np.zeros(runs) for k in METRICS} for m in METHODS}
    ceiling = np.zeros(runs)
    used = []
    for i in range(runs):
        rng = np.random.default_rng([seed, i])      # same seed = same result
        settings = random_settings(rng)
        for name, value in (fixed or {}).items():
            setattr(settings, name, value)
        scene = generate(settings, rng)
        for method, segment in METHODS.items():
            mask = segment(scene["image"])
            for metric, score in METRICS.items():
                scores[method][metric][i] = score(mask, scene["truth"])
        # Best possible IoU: hidden pixels cannot be seen by any method
        ceiling[i] = iou(scene["visible"], scene["truth"])
        used.append(settings)
    return scores, used, ceiling


def summary(x):
    """Mean and the half-width of the 95% confidence interval."""
    return float(np.mean(x)), float(1.96 * np.std(x, ddof=1) / np.sqrt(len(x)))


def running_mean(x):
    """Mean and 95% interval after 1, 2, 3 ... n runs."""
    n = np.arange(1, len(x) + 1)
    mean = np.cumsum(x) / n
    var = np.maximum(np.cumsum(x ** 2) / n - mean ** 2, 0)
    return n, mean, 1.96 * np.sqrt(var / n)


def sweep(name, values, runs=100, seed=100):
    """Change ONE input. The others stay at a medium level."""
    base = {"noise": 20.0, "light": 0.3, "occlusion": 0.1}
    out = {m: [] for m in METHODS}
    for v in values:
        scores, _, _ = monte_carlo(runs, seed, {**base, name: v})
        for m in METHODS:
            out[m].append(summary(scores[m]["IoU"]))
    return {m: np.array(v) for m, v in out.items()}


def heat_map(noises, lights, runs=40, seed=200):
    """Mean IoU for every pair (noise, light)."""
    out = {m: np.zeros((len(lights), len(noises))) for m in METHODS}
    for r, light in enumerate(lights):
        for c, noise in enumerate(noises):
            fixed = {"noise": noise, "light": light, "occlusion": 0.1}
            scores, _, _ = monte_carlo(runs, seed, fixed)
            for m in METHODS:
                out[m][r, c] = scores[m]["IoU"].mean()
    return out
