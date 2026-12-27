# Synthetic Test-Image Generator

**بيان عبدالمجيد تركمان — 3167119**

Course project for **Image Processing** and **Modeling & Simulation** (Topic 19).

We make test images with a computer, so the correct answer (ground truth) is
known for every pixel. Then we use a Monte Carlo simulation to find out which
segmentation method works best when the image gets worse.

## How it works

```
random settings -> generator -> segmentation -> scores -> repeat 1000 times
(simulation)       (model)      (image proc.)   (metrics)  (Monte Carlo)
```

| File | What it does |
|---|---|
| `generator.py` | Makes one image: shapes, hidden parts, uneven light, noise |
| `segmentation.py` | Clean-up and 3 methods: Otsu, Adaptive, Light-corrected |
| `metrics.py` | IoU, Dice, Accuracy |
| `simulation.py` | Monte Carlo runs, 95% confidence interval, sweeps |
| `real_check.py` | Measures a real photo and tests the prediction |
| `figures.py` | Charts and animations |
| `main.py` | Runs everything |
| `presentation_shots.py` | Moving pictures for the presentation |
| `demo.py` | Live demo with sliders |
| `test_project.py` | Checks that the code is correct |

## Run it

```
pip install -r requirements.txt
python test_project.py
python main.py
python demo.py
```

`main.py` needs about 3 minutes. Results go to the `results` folder.

## Results (1000 runs, seed 19)

| Method | IoU | Dice | Accuracy | Success (IoU >= 0.80) |
|---|---|---|---|---|
| Otsu | 0.755 | 0.846 | 0.960 | 44.8% |
| Adaptive | 0.691 | 0.808 | 0.959 | 22.6% |
| **Light-corrected** | **0.802** | **0.888** | **0.979** | **51.6%** |

The best possible IoU is about 0.84, because some parts of the objects are hidden.

## Limits

- Simple shapes, one background color, one type of noise.
- Only one real photo was tested.
- We first divided the image by the light. It found only 19 of 24 coins in the
  real photo, so we changed to subtraction. This means the photo helped us
  choose the method, so it is not a fully independent test.
- The light in the photo is at the edge of the model (light = 1.0).

## Sources

- N. Otsu, "A Threshold Selection Method from Gray-Level Histograms", 1979.
- J. Immerkaer, "Fast Noise Variance Estimation", 1996.
- Coins photo: sample image from the scikit-image library.
- Libraries: NumPy, OpenCV, Matplotlib.
