"""Run the full project:  python main.py

All results are saved in the `results` folder.
"""
import csv
import json
from pathlib import Path

import figures
import real_check
from simulation import GOOD, heat_map, monte_carlo, summary, sweep

RUNS = 1000
SEED = 19
OUT = Path(__file__).parent / "results"


def main():
    OUT.mkdir(exist_ok=True)

    print(f"1/5  Monte Carlo: {RUNS} random images ...")
    scores, used, ceiling = monte_carlo(RUNS, SEED)
    table = {}
    for m, s in scores.items():
        table[m] = {k: summary(v) for k, v in s.items()}
        table[m]["success"] = float((s["IoU"] >= GOOD).mean())
        print(f"     {m:16s} IoU {table[m]['IoU'][0]:.3f} +/- {table[m]['IoU'][1]:.3f}"
              f"   Dice {table[m]['Dice'][0]:.3f}"
              f"   Accuracy {table[m]['Accuracy'][0]:.3f}"
              f"   success {table[m]['success']:.1%}")
    gain = summary(scores["Light-corrected"]["IoU"] - scores["Otsu"]["IoU"])
    print(f"     Gain over Otsu {gain[0]:.3f} +/- {gain[1]:.3f}")
    print(f"     Best possible IoU (hidden parts) {ceiling.mean():.3f}")

    with open(OUT / "all_runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "noise", "light", "occlusion", "n_shapes"]
                   + [f"IoU {m}" for m in scores] + ["best possible IoU"])
        for i, s in enumerate(used):
            w.writerow([i + 1, round(s.noise, 2), round(s.light, 3),
                        round(s.occlusion, 3), s.n_shapes]
                       + [round(scores[m]["IoU"][i], 4) for m in scores]
                       + [round(ceiling[i], 4)])

    print("2/5  Change one input at a time ...")
    tests = {"noise": ([0, 10, 20, 30, 40, 50, 60], "Noise (gray levels)", False),
             "light": ([0, .2, .4, .6, .8], "Light strength (0 = even)", False),
             "occlusion": ([0, .1, .2, .3], "Hidden part of objects (%)", True)}
    sweeps = {}
    for name, (values, label, percent) in tests.items():
        result = sweep(name, values)
        figures.sweep_plot(values, result, label, OUT / f"chart_{name}.png", percent)
        sweeps[name] = {"values": values,
                        **{m: r[:, 0].round(4).tolist() for m, r in result.items()}}

    print("3/5  Heat map (noise x light) ...")
    noises, lights = [0, 20, 40, 60], [0, .2, .4, .6, .8]
    figures.heat_maps(noises, lights, heat_map(noises, lights), OUT / "chart_heatmap.png")

    print("4/5  Check with a real photo ...")
    real = real_check.run()
    print(f"     Measured: noise {real['noise']:.1f}, light drop {real['drop']:.2f}"
          f"  ->  model input light = {real['light']:.2f}")
    for m, p in real["prediction"].items():
        print(f"     {m:16s} predicted IoU {p['iou']:.2f}, correct count in "
              f"{p['count_ok']:.0%} of runs | real photo: {real['counts'][m]} of "
              f"{real_check.REAL_COINS} coins")

    print("5/5  Pictures and animations ...")
    figures.convergence(scores["Light-corrected"]["IoU"], OUT / "chart_convergence.png")
    figures.stage_images(OUT)
    figures.coins(real, OUT)
    figures.build_animation(OUT / "animation_build.gif")
    figures.monte_carlo_animation(scores, SEED, OUT / "animation_monte_carlo.gif")

    numbers = {"runs": RUNS, "seed": SEED, "table": table, "gain": gain,
               "best_possible": float(ceiling.mean()), "sweeps": sweeps,
               "real": {k: real[k] for k in
                        ("noise", "drop", "light", "prediction", "counts")}}
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=2))
    print("Done. Open the results folder.")


if __name__ == "__main__":
    main()
