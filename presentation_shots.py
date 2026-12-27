"""Make the moving pictures for the presentation:  python presentation_shots.py"""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

import figures                                  # sets the chart style
from generator import Settings, generate
from metrics import iou
from real_check import PHOTO
from segmentation import adaptive, clean_up, light_corrected, otsu
from simulation import heat_map, random_settings, sweep

OUT = Path(__file__).parent / "results"
ORANGE_BGR = (12, 89, 232)


def wall(path, seed, columns=8, rows=5, tile=240):
    """A wall of random test images. Every third image shows its truth."""
    lines = []
    for r in range(rows):
        line = []
        for c in range(columns):
            rng = np.random.default_rng([seed, r, c])
            scene = generate(random_settings(rng), rng)
            picture = scene["image"]
            if (r + c) % 3 == 0:
                picture = scene["truth"].astype(np.uint8) * 255
            picture = cv2.resize(picture, (tile - 12, tile - 12))
            line.append(cv2.copyMakeBorder(cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR),
                                           6, 6, 6, 6, cv2.BORDER_CONSTANT,
                                           value=(61, 33, 20)))
        lines.append(np.hstack(line))
    image = np.vstack(lines)[60:1140]
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 85])


def scan(path):
    """A line moves over the real photo and changes it into a mask."""
    photo = cv2.imread(str(PHOTO), cv2.IMREAD_GRAYSCALE)
    mask = light_corrected(photo).astype(np.uint8) * 255
    size = (960, 758)
    photo = cv2.cvtColor(cv2.resize(photo, size), cv2.COLOR_GRAY2BGR)
    mask = cv2.cvtColor(cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST),
                        cv2.COLOR_GRAY2BGR)
    half = size[0] // 2
    xs = np.r_[np.linspace(half, size[0], 14), [size[0]] * 12,
               np.linspace(size[0], 0, 26), [0] * 6, np.linspace(0, half, 14)]
    frames = []
    for x in xs.astype(int):
        f = photo.copy()
        f[:, :x] = mask[:, :x]
        if 0 < x < size[0]:
            cv2.line(f, (x, 0), (x, size[1]), ORANGE_BGR, 10)
        frames.append(f)
    save_gif(frames, path, 90)


def save_gif(frames, path, ms):
    from PIL import Image
    pictures = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(48)
                for f in frames]
    pictures[0].save(path, save_all=True, append_images=pictures[1:],
                     duration=ms, loop=0)


def threshold_move(path):
    """Move the threshold up and down and see what happens to the mask."""
    image = clean_up(figures.example_scene()["image"])
    values = np.r_[np.linspace(70, 130, 16), np.linspace(130, 25, 28),
                   np.linspace(25, 70, 12)].astype(int)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 5.6))
    for ax, name in ((a, "Image"), (b, "Mask")):
        ax.axis("off")
        ax.set_title(name, fontsize=30, weight="bold")
    a.imshow(image, cmap="gray", vmin=0, vmax=180)
    view = b.imshow(image > 70, cmap="gray", vmin=0, vmax=1)
    fig.subplots_adjust(left=.01, right=.99, top=.9, bottom=.16, wspace=.04)
    text = fig.text(.5, .04, "", ha="center", fontsize=32, weight="bold",
                    color=figures.ORANGE)

    def draw(i):
        view.set_data(image > values[i])
        text.set_text(f"Threshold = {values[i]}")

    FuncAnimation(fig, draw, len(values)).save(path, PillowWriter(fps=8), dpi=100)
    plt.close(fig)


def light_move(path):
    """The light gets worse. Otsu loses objects, our method keeps them."""
    lights = np.r_[[.8] * 8, np.linspace(.8, 0, 8), [0] * 5, np.linspace(0, .8, 26), [.8] * 6]
    fig, axes = plt.subplots(1, 3, figsize=(16.4, 6.2))
    views, titles = [], []
    for ax, name in zip(axes, ("Image", "Otsu", "Light-corrected")):
        ax.axis("off")
        views.append(ax.imshow(np.zeros((256, 256)), cmap="gray", vmin=0, vmax=255))
        titles.append(ax.set_title(name, fontsize=32, weight="bold"))
    titles[2].set_color(figures.ORANGE)
    fig.subplots_adjust(left=.01, right=.99, top=.9, bottom=.02, wspace=.04)

    def draw(i):
        scene = generate(Settings(noise=8, light=lights[i], occlusion=0),
                         np.random.default_rng(figures.EXAMPLE_SEED))
        masks = [f(scene["image"]) for f in (otsu, light_corrected)]
        views[0].set_data(scene["image"])
        titles[0].set_text(f"Light strength {lights[i]:.1f}")
        for v, t, m, n in zip(views[1:], titles[1:], masks, ("Otsu", "Light-corrected")):
            v.set_data(m * 255)
            t.set_text(f"{n}: IoU {iou(m, scene['truth']):.2f}")

    FuncAnimation(fig, draw, len(lights)).save(path, PillowWriter(fps=7), dpi=85)
    plt.close(fig)


def strip(path, count=24, tile=160):
    """A long film strip of random images (it moves on the agenda slide)."""
    tiles = []
    for i in range(count):
        rng = np.random.default_rng([3, i])
        scene = generate(random_settings(rng), rng)
        picture = scene["truth"].astype(np.uint8) * 255 if i % 3 == 0 else scene["image"]
        picture = cv2.resize(picture, (tile - 12, tile - 12))
        tiles.append(cv2.copyMakeBorder(cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR),
                                        6, 6, 6, 6, cv2.BORDER_CONSTANT,
                                        value=(61, 33, 20)))
    cv2.imwrite(str(path), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])


def by_hand(path):
    """The problem: a person marks the pixels one by one."""
    truth = generate(Settings(occlusion=0), np.random.default_rng(2))["truth"]
    small = cv2.resize(truth.astype(np.uint8), (16, 16), interpolation=cv2.INTER_AREA)
    cells = 256
    fig, ax = plt.subplots(figsize=(5, 6.2))
    ax.axis("off")
    fig.subplots_adjust(left=.02, right=.98, top=.98, bottom=.16)
    view = ax.imshow(np.zeros((16, 16, 3)))
    box, = ax.plot([], [], "s", ms=20, mfc="none", mec=figures.ORANGE, mew=5)
    ax.set(xlim=(-.5, 15.5), ylim=(15.5, -.5))
    text = fig.text(.5, .04, "", ha="center", fontsize=27, weight="bold")
    steps = np.r_[cells - 60, np.arange(0, 100, 2), [100] * 6].astype(int)

    def draw(i):
        done = steps[i]
        picture = np.full((16, 16, 3), .55)
        picture[(np.indices((16, 16)).sum(0) % 2) == 0] = .6
        flat, answer = picture.reshape(-1, 3), small.reshape(-1)
        flat[:done] = answer[:done, None]
        view.set_data(picture)
        box.set_data([done % 16], [done // 16])
        text.set_text(f"Pixel {done} of 65,536")

    FuncAnimation(fig, draw, len(steps)).save(path, PillowWriter(fps=8), dpi=100)
    plt.close(fig)


def example_live(path):
    """The same scene with new noise in every frame. All scores are live."""
    base = figures.example_scene()["lit"].astype(float)
    truth = figures.example_scene()["truth"]
    names = ["Input", "Otsu", "Adaptive", "Corrected", "Truth"]
    fig, axes = plt.subplots(1, 5, figsize=(16.6, 4.5))
    views, scores = [], []
    for ax, name in zip(axes, names):
        ax.set(xticks=[], yticks=[])
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(name, fontsize=32, weight="bold")
        views.append(ax.imshow(np.zeros((256, 256)), cmap="gray", vmin=0, vmax=255))
        scores.append(ax.set_xlabel("", fontsize=32))
    views[4].set_data(truth * 255)
    scores[0].set_text("Live noise")
    scores[4].set_text("Known")
    fig.subplots_adjust(left=.005, right=.995, top=.88, bottom=.13, wspace=.06)
    log = []

    def draw(i):
        rng = np.random.default_rng([55, i])
        image = np.clip(np.round(base + rng.normal(0, 15, base.shape)), 0, 255).astype(np.uint8)
        views[0].set_data(image)
        row = []
        for k, segment in enumerate((otsu, adaptive, light_corrected), start=1):
            mask = segment(image)
            views[k].set_data(mask * 255)
            row.append(iou(mask, truth))
            scores[k].set_text(f"IoU {row[-1]:.2f}")
        log.append(row)

    FuncAnimation(fig, draw, 24).save(path, PillowWriter(fps=4), dpi=85)
    plt.close(fig)
    print("example IoU min", np.min(log, 0).round(3), "max", np.max(log, 0).round(3))


def count_coins(path):
    """Count the coins in the real photo, one by one."""
    photo = cv2.imread(str(PHOTO), cv2.IMREAD_GRAYSCALE)
    mask = light_corrected(photo).astype(np.uint8)
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    coins = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 150]
    coins.sort(key=lambda i: (round(centers[i][1] / 72), centers[i][0]))
    scale = 2
    big = cv2.cvtColor(cv2.resize(photo, None, fx=scale, fy=scale), cv2.COLOR_GRAY2BGR)
    frames, state = [], []
    canvas = big.copy()
    for number, i in enumerate(coins, start=1):
        x, y, w, h = (int(v) * scale for v in stats[i, :4])
        cv2.rectangle(canvas, (x, y), (x + w, y + h), ORANGE_BGR, 5)
        state.append((canvas.copy(), number))
    for picture, number in [state[-1]] * 3 + [(big, 0)] * 3 + state + [state[-1]] * 14:
        bar = np.full((110, big.shape[1], 3), (61, 33, 20), np.uint8)
        cv2.putText(bar, f"Coins: {number}", (210, 78), cv2.FONT_HERSHEY_SIMPLEX,
                    2.1, (240, 245, 247), 6, cv2.LINE_AA)
        frames.append(np.vstack([picture, bar]))
    save_gif(frames, path, 200)


def line_move(path, values, result, xlabel, percent=False):
    """Draw a line chart from left to right. The first frame is complete."""
    x = np.array(values) * (100 if percent else 1)
    fine = np.linspace(x[0], x[-1], 40)
    fig, ax = plt.subplots(figsize=(10.8, 7))
    lines, dots = {}, {}
    for m, r in result.items():
        color = figures.COLORS[m]
        lines[m], = ax.plot([], [], figures.STYLES[m], color=color, label=m)
        dots[m], = ax.plot([], [], "o", color=color, ms=18)
    ax.set(xlabel=xlabel, ylabel="Mean IoU", ylim=(.4, 1), xlim=(x[0], x[-1] * 1.03))
    ax.legend(loc="lower left")
    fig.tight_layout()
    steps = [39] * 2 + list(range(40)) + [39] * 16

    def draw(i):
        now = fine[:steps[i] + 1]
        for m, r in result.items():
            y = np.interp(now, x, r[:, 0])
            lines[m].set_data(now, y)
            dots[m].set_data(now[-1:], y[-1:])

    FuncAnimation(fig, draw, len(steps)).save(path, PillowWriter(fps=10), dpi=100)
    plt.close(fig)


def heat_move(path):
    """Fill the two heat maps square by square."""
    noises, lights = [0, 20, 40, 60], [0, .2, .4, .6, .8]
    maps = heat_map(noises, lights)
    names = ["Otsu", "Light-corrected"]
    fig, axes = plt.subplots(1, 2, figsize=(16.4, 7), sharey=True)
    views, words = [], []
    for ax, name in zip(axes, names):
        cmap = plt.get_cmap("Oranges").with_extremes(bad="#FFFFFF")
        views.append(ax.imshow(np.ma.masked_all((5, 4)), cmap=cmap, vmin=.4, vmax=1,
                               origin="lower", aspect="auto"))
        words.append({(r, c): ax.text(c, r, f"{v:.2f}", ha="center", va="center",
                                      color="white" if v > .78 else figures.NAVY)
                      for (r, c), v in np.ndenumerate(maps[name])})
        ax.set_xticks(range(4), [str(v) for v in noises])
        ax.set_yticks(range(5), [f"{v:g}" for v in lights])
        ax.set_title(name)
        ax.set_xlabel("Noise (gray levels)")
    axes[0].set_ylabel("Light strength")
    fig.tight_layout()
    steps = [20] * 2 + list(range(21)) + [20] * 14

    def draw(i):
        for view, word, name in zip(views, words, names):
            shown = np.arange(20).reshape(5, 4) < steps[i]
            view.set_data(np.ma.masked_where(~shown, maps[name]))
            for key, t in word.items():
                t.set_visible(bool(shown[key]))

    FuncAnimation(fig, draw, len(steps)).save(path, PillowWriter(fps=6), dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    wall(OUT / "shot_wall_1.jpg", 1)
    wall(OUT / "shot_wall_2.jpg", 2)
    scan(OUT / "shot_scan.gif")
    threshold_move(OUT / "shot_threshold.gif")
    light_move(OUT / "shot_light.gif")
    strip(OUT / "shot_strip.jpg")
    by_hand(OUT / "shot_by_hand.gif")
    example_live(OUT / "shot_example.gif")
    count_coins(OUT / "shot_count.gif")
    noise = [0, 10, 20, 30, 40, 50, 60]
    light = [0, .2, .4, .6, .8]
    hidden = [0, .1, .2, .3]
    line_move(OUT / "shot_chart_noise.gif", noise, sweep("noise", noise),
              "Noise (gray levels)")
    line_move(OUT / "shot_chart_light.gif", light, sweep("light", light),
              "Light strength (0 = even)")
    line_move(OUT / "shot_chart_hidden.gif", hidden, sweep("occlusion", hidden),
              "Hidden part of objects (%)", percent=True)
    heat_move(OUT / "shot_heatmap.gif")
    print("Done. Look for the files that start with shot_ in results.")
