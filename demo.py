"""Live demo for the presentation:  python demo.py

Move the sliders. The image, the mask and the scores change at once.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider

from generator import Settings, generate
from metrics import iou
from segmentation import METHODS

seed = 5
fig, axes = plt.subplots(1, 5, figsize=(16, 6))
fig.subplots_adjust(bottom=0.35, left=0.03, right=0.97)
views = []
for ax, name in zip(axes, ["Input", "Ground truth", *METHODS]):
    ax.set_title(name)
    ax.axis("off")
    views.append(ax.imshow(np.zeros((256, 256)), cmap="gray", vmin=0, vmax=255))

sliders = {
    "noise": Slider(fig.add_axes([.2, .22, .5, .04]), "Noise", 0, 80, valinit=15),
    "light": Slider(fig.add_axes([.2, .15, .5, .04]), "Light", 0, 1, valinit=.8),
    "occlusion": Slider(fig.add_axes([.2, .08, .5, .04]), "Hidden", 0, .4, valinit=.08),
}
button = Button(fig.add_axes([.8, .12, .12, .1]), "New image")


def update(_=None):
    values = {k: s.val for k, s in sliders.items()}
    scene = generate(Settings(**values), np.random.default_rng(seed))
    views[0].set_data(scene["image"])
    views[1].set_data(scene["truth"] * 255)
    for ax, view, (name, segment) in zip(axes[2:], views[2:], METHODS.items()):
        mask = segment(scene["image"])
        view.set_data(mask * 255)
        ax.set_title(f"{name}\nIoU = {iou(mask, scene['truth']):.2f}")
    fig.canvas.draw_idle()


def new_image(_):
    global seed
    seed += 1
    update()


for s in sliders.values():
    s.on_changed(update)
button.on_clicked(new_image)
update()

if __name__ == "__main__":
    plt.show()
