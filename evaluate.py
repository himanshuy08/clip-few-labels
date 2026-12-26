"""Final step: measure everything on the 5,000 test images.

This is the only file that uses the test images. Run it after train.py.

Run: python evaluate.py
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from data import get_dataset, get_split
from features import get_image_features, get_text_features
from train import METHODS, RESULTS_DIR, SEEDS, SHOTS, WEIGHTS_FILE, WRONG_PERCENT, accuracy

COLORS = {"random start": "#257de0", "CLIP start": "#f47230"}
INK, GREY, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
    "axes.edgecolor": "#c2c2c2", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
    "savefig.dpi": 160, "savefig.bbox": "tight",
})


def draw_line(ax, x, results, keys, method, shift):
    """Mean of the 5 seeds, with bars showing plus and minus one std.

    shift moves the two methods slightly apart, so neither hides the other.
    """
    x = np.array(x) + (shift if method == "CLIP start" else -shift)
    mean = [results[key].mean() for key in keys]
    std = [results[key].std(ddof=1) for key in keys]
    ax.errorbar(x, mean, yerr=std, label=method, color=COLORS[method], linewidth=2, marker="o",
                markersize=8, markeredgecolor="white", markeredgewidth=1.5, elinewidth=1.5, capsize=3)


def draw_zero_shot(ax, zero_shot, label=None):
    ax.axhline(zero_shot, color=GREY, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1, label=label)


def plot_photos(results, zero_shot):
    """Experiment A: accuracy as the number of photos grows."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(SHOTS))
    for method in METHODS:
        draw_line(ax, x, results, [(method, shots, 0) for shots in SHOTS], method, 0.05)
    draw_zero_shot(ax, zero_shot)
    ax.text(x[-1] + 0.2, zero_shot + 0.5, f"zero-shot {zero_shot:.1f}%", color=GREY, ha="right", va="bottom")
    ax.set_xticks(x, SHOTS)
    ax.set_xlabel("Labelled photos per class")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Accuracy with correct labels (mean ± std, 5 seeds)", loc="left")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(RESULTS_DIR / "accuracy_vs_photos.png")
    plt.close(fig)


def plot_wrong_labels(results, zero_shot):
    """Experiment B: accuracy as more labels are wrong. One panel per photo count."""
    fig, axes = plt.subplots(1, len(SHOTS), figsize=(13, 4), sharey=True)
    for ax, shots in zip(axes, SHOTS):
        for method in METHODS:
            draw_line(ax, WRONG_PERCENT, results,
                      [(method, shots, percent) for percent in WRONG_PERCENT], method, 1.2)
        draw_zero_shot(ax, zero_shot, f"zero-shot {zero_shot:.1f}%")
        ax.set_xticks(WRONG_PERCENT)
        ax.set_xlim(-6, 46)
        ax.set_title(f"{shots} photo{'s' if shots > 1 else ''} per class", fontsize=11)
    axes[0].set_ylabel("Test accuracy (%)")
    fig.supxlabel("Wrong training labels (%)", color=GREY, fontsize=10, y=0.0)
    fig.suptitle("Accuracy with wrong labels (mean ± std, 5 seeds)", x=0.07, y=1.1, ha="left")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=3,
               loc="upper left", bbox_to_anchor=(0.06, 1.05))
    fig.savefig(RESULTS_DIR / "accuracy_vs_wrong_labels.png")
    plt.close(fig)


def confusion(predictions, labels, n):
    """Row = true class, column = answer, in percent of the true class."""
    table = torch.bincount(labels * n + predictions, minlength=n * n).view(n, n).double()
    return (100 * table / table.sum(dim=1, keepdim=True)).numpy()


def plot_confusion(tables, classes):
    blues = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True)
    for ax, (title, table) in zip(axes, tables.items()):
        ax.imshow(table, cmap=blues, vmin=0, vmax=100)
        for row, column in np.argwhere(table >= 0.5):
            value = table[row, column]
            ax.text(column, row, f"{value:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if value > 45 else INK)
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Model's answer")
        ax.set_title(title, loc="left")
        ax.grid(False)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("True class")
    fig.suptitle("Answers for each true class (%), test images", x=0.08, ha="left")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png")
    plt.close(fig)


def first_above(results, method, percent, zero_shot, every_seed):
    """Fewest photos per class where the method beats zero-shot."""
    for shots in SHOTS:
        scores = results[method, shots, percent]
        if (scores.min() if every_seed else scores.mean()) > zero_shot:
            return shots
    return "never"


def main():
    classes = get_dataset().classes
    data = get_image_features()
    text = get_text_features(classes)
    test = get_split(data["labels"].numpy())["test"]
    x, y = data["features"][test], data["labels"][test]

    zero_shot = accuracy(text, x, y).item()
    trained = torch.load(WEIGHTS_FILE, weights_only=True)
    results = {}
    for name, weights in trained.items():
        method, shots, percent = name.split("|")
        results[method, int(shots), int(percent)] = accuracy(weights, x, y).numpy()

    # Save one row per experiment, including the 5 separate seeds.
    with open(RESULTS_DIR / "results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "photos_per_class", "wrong_label_percent", "mean_accuracy",
                         "std_accuracy", "gain_over_zero_shot"] + [f"seed_{s}" for s in SEEDS])
        writer.writerow(["zero-shot", 0, 0, f"{zero_shot:.2f}", "", "0.00"] + [""] * len(SEEDS))
        for (method, shots, percent), scores in results.items():
            writer.writerow([method, shots, percent, f"{scores.mean():.2f}", f"{scores.std(ddof=1):.2f}",
                             f"{scores.mean() - zero_shot:.2f}"] + [f"{s:.2f}" for s in scores])

    print(f"zero-shot test accuracy: {zero_shot:.2f}%\n")
    print(f"{'method':13s} {'photos':>6s}" + "".join(f"{p:>9d}% wrong" for p in WRONG_PERCENT))
    for method in METHODS:
        for shots in SHOTS:
            cells = [results[method, shots, p] for p in WRONG_PERCENT]
            print(f"{method:13s} {shots:6d}" + "".join(
                f"   {s.mean():5.1f} +/-{s.std(ddof=1):4.1f}" for s in cells))

    print("\nfewest photos per class that beat zero-shot (on average / in all 5 seeds)")
    for method in METHODS:
        for percent in WRONG_PERCENT:
            print(f"{method:13s} {percent:2d}% wrong: "
                  f"{first_above(results, method, percent, zero_shot, False)} / "
                  f"{first_above(results, method, percent, zero_shot, True)}")

    print("\nCLIP start minus random start, same photos and labels (points)")
    for shots in SHOTS:
        gaps = [results["CLIP start", shots, p] - results["random start", shots, p] for p in WRONG_PERCENT]
        print(f"{shots:2d} photos" + "".join(f"   {g.mean():+5.1f} +/-{g.std(ddof=1):4.1f}" for g in gaps))

    plot_photos(results, zero_shot)
    plot_wrong_labels(results, zero_shot)
    most = max(SHOTS)
    answers = (x @ trained[f"CLIP start|{most}|0"].transpose(1, 2)).argmax(dim=-1)
    plot_confusion({
        "Zero-shot": confusion((x @ text.T).argmax(dim=1), y, len(classes)),
        f"CLIP start, {most} photos per class (5 seeds together)":
            confusion(answers.flatten(), y.repeat(len(SEEDS)), len(classes)),
    }, classes)


if __name__ == "__main__":
    main()
