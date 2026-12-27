"""Draw all charts, pictures and animations. No calculations happen here."""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from generator import Settings, generate
from segmentation import METHODS
from simulation import running_mean

NAVY, ORANGE, GRAY = "#14213D", "#E8590C", "#8D99AE"
COLORS = {"Otsu": GRAY, "Adaptive": NAVY, "Light-corrected": ORANGE}
STYLES = {"Otsu": "--", "Adaptive": ":", "Light-corrected": "-"}

plt.rcParams.update({
    "font.size": 26, "axes.edgecolor": NAVY, "axes.labelcolor": NAVY,
    "text.color": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 5, "savefig.dpi": 150, "legend.frameon": False})


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def example_scene():
    """One fixed scene that we use everywhere, so people can follow the story."""
    return generate(Settings(noise=15, light=0.8, occlusion=0.08, n_shapes=6),
                    np.random.default_rng(EXAMPLE_SEED))


EXAMPLE_SEED = 5


def stage_images(out):
    """Save every stage of the example scene as a separate picture."""
    scene = example_scene()
    pictures = {"1_shapes": scene["shapes"], "2_hidden": scene["hidden"],
                "3_light": scene["lit"], "4_noise": scene["image"],
                "5_truth": scene["truth"].astype(np.uint8) * 255}
    for name, segment in METHODS.items():
        pictures["6_mask_" + name] = segment(scene["image"]).astype(np.uint8) * 255
    for name, picture in pictures.items():
        big = cv2.resize(picture, (768, 768), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out / f"stage_{name}.png"), big)


def convergence(score, path):
    n, mean, half = running_mean(score)
    fig, ax = plt.subplots(figsize=(10.4, 7))
    ax.fill_between(n[9:], (mean - half)[9:], (mean + half)[9:], color=ORANGE, alpha=.25)
    ax.plot(n[9:], mean[9:], color=ORANGE)
    ax.set(xlabel="Number of runs", ylabel="Mean IoU", xlim=(0, len(n)))
    save(fig, path)


def sweep_plot(values, result, xlabel, path, percent=False):
    fig, ax = plt.subplots(figsize=(10.8, 7))
    x = np.array(values) * (100 if percent else 1)
    for m, r in result.items():
        ax.plot(x, r[:, 0], STYLES[m], color=COLORS[m], marker="o", ms=12, label=m)
        ax.fill_between(x, r[:, 0] - r[:, 1], r[:, 0] + r[:, 1],
                        color=COLORS[m], alpha=.18)
    ax.set(xlabel=xlabel, ylabel="Mean IoU", ylim=(.4, 1))
    ax.legend(loc="lower left")
    save(fig, path)


def heat_maps(noises, lights, maps, path):
    names = ["Otsu", "Light-corrected"]
    fig, axes = plt.subplots(1, 2, figsize=(16.4, 7), sharey=True)
    for ax, name in zip(axes, names):
        ax.imshow(maps[name], cmap="Oranges", vmin=.4, vmax=1, origin="lower",
                  aspect="auto")
        for (r, c), v in np.ndenumerate(maps[name]):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center",
                    color="white" if v > .78 else NAVY)
        ax.set_xticks(range(len(noises)), [f"{v:g}" for v in noises])
        ax.set_yticks(range(len(lights)), [f"{v:g}" for v in lights])
        ax.set_title(name)
        ax.set_xlabel("Noise (gray levels)")
    axes[0].set_ylabel("Light strength")
    save(fig, path)


def coins(real, out):
    cv2.imwrite(str(out / "coins_photo.png"), real["photo"])
    for m, mask in real["masks"].items():
        cv2.imwrite(str(out / f"coins_{m}.png"), mask.astype(np.uint8) * 255)


def build_animation(path):
    """GIF 1: how one test image is made, then segmented."""
    s = example_scene()
    mask = METHODS["Light-corrected"](s["image"]).astype(np.uint8) * 255
    steps = [("1. Draw shapes", s["shapes"]), ("2. Hide some parts", s["hidden"]),
             ("3. Uneven light", s["lit"]), ("4. Add noise", s["image"]),
             ("5. Find objects", mask)]
    fig, ax = plt.subplots(figsize=(7, 7.6))
    ax.axis("off")
    view = ax.imshow(steps[0][1], cmap="gray", vmin=0, vmax=255)
    title = ax.set_title(steps[0][0], fontsize=34, weight="bold")
    fig.tight_layout()

    def draw(i):
        k, t = divmod(i, 10)
        a = steps[max(k - 1, 0)][1].astype(float)
        b = steps[k][1].astype(float)
        w = min(t / 3, 1)                       # short fade between steps
        view.set_data((1 - w) * a + w * b)
        title.set_text(steps[k][0])
        return view, title

    FuncAnimation(fig, draw, 50).save(path, PillowWriter(fps=6), dpi=80)
    plt.close(fig)


def monte_carlo_animation(scores, seed, path, frames=40):
    """GIF 2: random images on the left, running mean on the right."""
    from simulation import random_settings
    runs = len(scores["Otsu"]["IoU"])
    # more runs per frame as the time goes on
    stops = np.unique(np.geomspace(5, runs, frames).astype(int))
    stops = np.r_[runs, stops]                  # first frame = final result (for PDF)
    means = {m: running_mean(s["IoU"])[1] for m, s in scores.items()}
    fig, (left, right) = plt.subplots(1, 2, figsize=(16.4, 6.6),
                                      gridspec_kw={"width_ratios": [1, 1.5]})
    left.axis("off")
    view = left.imshow(np.zeros((256, 256)), cmap="gray", vmin=0, vmax=255)
    right.set(xlim=(0, runs), ylim=(.4, 1), xlabel="Number of runs",
              ylabel="Mean IoU")
    lines = {m: right.plot([], [], STYLES[m], color=COLORS[m], label=m)[0]
             for m in scores}
    right.legend(loc="lower right", fontsize=24)
    title = left.set_title("Run 1", fontsize=32, weight="bold")
    fig.tight_layout()

    def draw(i):
        n = stops[min(i, len(stops) - 1)]
        rng = np.random.default_rng([seed, n - 1])
        view.set_data(generate(random_settings(rng), rng)["image"])
        title.set_text(f"Run {n}")
        for m, line in lines.items():
            line.set_data(np.arange(1, n + 1), means[m][:n])

    FuncAnimation(fig, draw, len(stops) + 12).save(path, PillowWriter(fps=6), dpi=90)
    plt.close(fig)
