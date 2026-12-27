"""STEP 1 - Make a synthetic (fake) test image.

We draw the shapes ourselves, so we know the correct answer for every pixel.
That correct answer is called the GROUND TRUTH.
"""
from dataclasses import dataclass

import cv2
import numpy as np

SIZE = 256          # image is 256 x 256 pixels
BACKGROUND = 70     # background gray level (0 = black, 255 = white)
OBJECT = 150        # object gray level


@dataclass
class Settings:
    """The input parameters of the model."""
    noise: float = 20.0      # standard deviation of the noise (gray levels)
    light: float = 0.4       # 0 = even light, 0.8 = very uneven light
    occlusion: float = 0.1   # part of the objects that is hidden (0 to 1)
    n_shapes: int = 6        # how many shapes we try to place


def draw_shape(mask, kind, center, radius, angle):
    """Draw one white shape on a black mask."""
    x, y = center
    if kind == "circle":
        cv2.circle(mask, (x, y), radius, 255, -1)
        return
    corners = 4 if kind == "square" else 3
    a = angle + np.arange(corners) * 2 * np.pi / corners
    points = np.stack([x + radius * np.cos(a), y + radius * np.sin(a)], axis=1)
    cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 255)


def place_shapes(rng, n_shapes):
    """Put shapes in random places. Shapes never touch each other."""
    mask = np.zeros((SIZE, SIZE), np.uint8)
    placed = []
    for _ in range(300):                       # 300 tries is enough
        if len(placed) == n_shapes:
            break
        r = int(rng.integers(16, 33))
        x, y = (int(v) for v in rng.integers(r + 4, SIZE - r - 4, size=2))
        if all(np.hypot(x - px, y - py) > r + pr + 8 for px, py, pr in placed):
            kind = rng.choice(["circle", "square", "triangle"])
            draw_shape(mask, kind, (x, y), r, rng.uniform(0, 2 * np.pi))
            placed.append((x, y, r))
    return mask > 0, len(placed)


def hide_parts(rng, truth, fraction):
    """Cover the objects with small background patches until `fraction` is hidden."""
    cover = np.zeros((SIZE, SIZE), np.uint8)
    ys, xs = np.nonzero(truth)
    target = fraction * len(xs)
    while (truth & (cover > 0)).sum() < target:
        i = rng.integers(len(xs))
        half_w, half_h = (int(v) for v in rng.integers(4, 10, size=2))
        cv2.rectangle(cover, (int(xs[i]) - half_w, int(ys[i]) - half_h),
                      (int(xs[i]) + half_w, int(ys[i]) + half_h), 255, -1)
    return cover > 0


def make_light(rng, strength):
    """A lamp at a random place: bright near the lamp, dark far from it."""
    lx, ly = rng.uniform(0, SIZE, size=2)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    distance2 = (xx - lx) ** 2 + (yy - ly) ** 2
    lamp = np.exp(-distance2 / (2 * (0.6 * SIZE) ** 2))   # from 0 to 1
    return 1 - strength * (1 - lamp)


def generate(settings, rng):
    """Return a dictionary with the final image, the truth and every stage."""
    truth, count = place_shapes(rng, settings.n_shapes)
    cover = hide_parts(rng, truth, settings.occlusion)
    visible = truth & ~cover

    shapes = np.where(truth, OBJECT, BACKGROUND).astype(np.float64)
    hidden = np.where(visible, OBJECT, BACKGROUND).astype(np.float64)
    lit = hidden * make_light(rng, settings.light)
    noisy = lit + rng.normal(0, settings.noise, lit.shape)

    def to_image(a):
        return np.clip(np.round(a), 0, 255).astype(np.uint8)

    return {"image": to_image(noisy), "truth": truth, "visible": visible,
            "count": count, "shapes": to_image(shapes),
            "hidden": to_image(hidden), "lit": to_image(lit)}
