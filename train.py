"""Train the two linear classifiers. The test images are never used here.

1. Choose learning rate and weight decay on the validation images.
2. Train every classifier with those settings and save the weights.

Run: python train.py
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import get_dataset, get_split
from features import get_image_features, get_text_features

METHODS = ["random start", "CLIP start"]
SHOTS = [1, 2, 4, 8, 16]      # photos per class
WRONG_PERCENT = [0, 20, 40]   # percentage of training labels made wrong
SEEDS = [0, 1, 2, 3, 4]
NUM_CLASSES = 10

LEARNING_RATES = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
WEIGHT_DECAYS = [0, 0.1, 1, 10, 100]
STEPS = 300
SCALE = 100  # CLIP multiplies its similarities by 100, so we do too

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = Path("results")
WEIGHTS_FILE = Path("cache/classifiers.pt")


def pick_photos(pool, labels, shots, seed):
    """Pick the same number of photos from each class.

    With the same seed, the 2-photo set contains the 1-photo set, and so on.
    """
    rng = np.random.default_rng([seed, 0])
    chosen = [rng.permutation(pool[labels[pool] == c])[:shots] for c in range(NUM_CLASSES)]
    return np.concatenate(chosen)


def add_wrong_labels(labels, percent, seed):
    """Change some labels to a random different class."""
    rng = np.random.default_rng([seed, 1])
    order = rng.permutation(len(labels))
    shift = rng.integers(1, NUM_CLASSES, size=len(labels))  # 1 to 9, so never the same class
    wrong = order[:round(len(labels) * percent / 100)]
    labels = labels.copy()
    labels[wrong] = (labels[wrong] + shift[wrong]) % NUM_CLASSES
    return labels


def make_training_sets(features, labels, pool, shots, percent):
    """Build one small training set per seed. Both methods use the same ones."""
    x, y = [], []
    for seed in SEEDS:
        photos = pick_photos(pool, labels, shots, seed)
        x.append(features[photos])
        y.append(torch.from_numpy(add_wrong_labels(labels[photos], percent, seed)))
    return torch.stack(x).to(DEVICE), torch.stack(y).to(DEVICE)


def start_weights(method, text):
    """One set of weights per seed: (seeds, classes, 512)."""
    if method == "CLIP start":
        return text.to(DEVICE).repeat(len(SEEDS), 1, 1)
    # Tiny random numbers, so the start itself has almost no effect on the answers.
    starts = [torch.randn(text.shape, generator=torch.Generator().manual_seed(s)) for s in SEEDS]
    return 0.001 * torch.stack(starts).to(DEVICE)


def train(method, x, y, text, learning_rate, weight_decay):
    """Train the 5 seeds side by side. They do not affect each other."""
    weights = start_weights(method, text).requires_grad_()
    optimizer = torch.optim.AdamW([weights], lr=learning_rate, weight_decay=weight_decay)
    for _ in range(STEPS):
        scores = SCALE * x @ weights.transpose(1, 2)
        loss = F.cross_entropy(scores.flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return weights.detach()


def accuracy(weights, x, y):
    """Accuracy in percent, one number per seed."""
    predictions = (x @ weights.transpose(-1, -2)).argmax(dim=-1)
    return 100 * (predictions == y).double().mean(dim=-1)


def choose_settings(training_sets, x_val, y_val, text):
    """Pick the settings with the best validation accuracy, averaged over
    1 to 16 photos per class and all seeds. Correct labels only."""
    best, rows = {}, []
    for method in METHODS:
        for lr in LEARNING_RATES:
            for wd in WEIGHT_DECAYS:
                scores = [accuracy(train(method, *training_sets[shots, 0], text, lr, wd),
                                   x_val, y_val).mean().item() for shots in SHOTS]
                rows.append({"method": method, "learning_rate": lr, "weight_decay": wd,
                             "val_accuracy": round(float(np.mean(scores)), 3)})
        own = [row for row in rows if row["method"] == method]
        best[method] = max(own, key=lambda row: row["val_accuracy"])
        print("chosen:", best[method], flush=True)
    return best, rows


def save_csv(name, rows):
    with open(RESULTS_DIR / name, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def swap_settings(best, training_sets, x_val, y_val, text):
    """Side check: is a gap caused by the start, or by the chosen settings?

    Train each start with its own settings and with the other method's settings.
    """
    rows = []
    for (shots, percent), (x, y) in training_sets.items():
        for method in METHODS:
            for source in METHODS:
                weights = train(method, x, y, text,
                                best[source]["learning_rate"], best[source]["weight_decay"])
                rows.append({"photos_per_class": shots, "wrong_label_percent": percent,
                             "start": method, "settings_from": source,
                             "val_accuracy": round(accuracy(weights, x_val, y_val).mean().item(), 2)})
    return rows


def main():
    data = get_image_features()
    features, labels = data["features"], data["labels"].numpy()
    text = get_text_features(get_dataset().classes)
    split = get_split(labels)
    pool = np.array(split["pool"])
    x_val = features[split["val"]].to(DEVICE)
    y_val = data["labels"][split["val"]].to(DEVICE)
    zero_shot = accuracy(text.to(DEVICE), x_val, y_val).item()
    print(f"zero-shot validation accuracy: {zero_shot:.1f}%")

    training_sets = {(shots, percent): make_training_sets(features, labels, pool, shots, percent)
                     for shots in SHOTS for percent in WRONG_PERCENT}

    best, rows = choose_settings(training_sets, x_val, y_val, text)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "best_settings.json").write_text(json.dumps(best, indent=2))
    save_csv("tuning.csv", rows)
    save_csv("settings_check.csv", swap_settings(best, training_sets, x_val, y_val, text))

    # Now train everything with the chosen settings, and save the weights.
    trained = {}
    for method in METHODS:
        lr, wd = best[method]["learning_rate"], best[method]["weight_decay"]
        for (shots, percent), (x, y) in training_sets.items():
            trained[f"{method}|{shots}|{percent}"] = train(method, x, y, text, lr, wd).cpu()
    torch.save(trained, WEIGHTS_FILE)
    print(f"saved {len(trained)} x {len(SEEDS)} seeds = {len(trained) * len(SEEDS)} classifiers")


if __name__ == "__main__":
    main()
