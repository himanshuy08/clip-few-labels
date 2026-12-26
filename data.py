"""Download EuroSAT (RGB) and split it into test, validation and training pool.

Run: python data.py
"""
import json
import os
from pathlib import Path

import certifi
import numpy as np
from torchvision.datasets import EuroSAT

# Use up-to-date security certificates, or the download can fail.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

DATA_DIR = "data"
SPLIT_FILE = Path("splits/split.json")
SEED = 0
TEST_PER_CLASS = 500  # 10 classes x 500 = 5,000 test images
VAL_PER_CLASS = 50    # 10 classes x 50 = 500 validation images


def get_dataset(transform=None, download=False):
    return EuroSAT(DATA_DIR, transform=transform, download=download)


def make_split(labels):
    """Shuffle each class, then cut it into test, validation and pool."""
    rng = np.random.default_rng(SEED)
    split = {"test": [], "val": [], "pool": []}
    for c in np.unique(labels):
        images = rng.permutation(np.flatnonzero(labels == c))
        val_end = TEST_PER_CLASS + VAL_PER_CLASS
        split["test"] += images[:TEST_PER_CLASS].tolist()
        split["val"] += images[TEST_PER_CLASS:val_end].tolist()
        split["pool"] += images[val_end:].tolist()
    return {name: sorted(indices) for name, indices in split.items()}


def check_split(split, labels):
    """Stop if any image is in two parts, missing, or the classes are unbalanced."""
    test, val, pool = set(split["test"]), set(split["val"]), set(split["pool"])
    assert not (test & val or test & pool or val & pool), "parts overlap"
    everything = split["test"] + split["val"] + split["pool"]
    assert sorted(everything) == list(range(len(labels))), "images missing or repeated"
    assert (np.bincount(labels[split["test"]]) == TEST_PER_CLASS).all()
    assert (np.bincount(labels[split["val"]]) == VAL_PER_CLASS).all()


def get_split(labels):
    """Load the saved split. Make and save it the first time."""
    labels = np.asarray(labels)
    if SPLIT_FILE.exists():
        split = json.loads(SPLIT_FILE.read_text())
    else:
        split = make_split(labels)
        SPLIT_FILE.parent.mkdir(exist_ok=True)
        SPLIT_FILE.write_text(json.dumps(split))
    check_split(split, labels)
    return split


if __name__ == "__main__":
    dataset = get_dataset(download=True)
    labels = np.array(dataset.targets)
    split = get_split(labels)
    print(f"{len(dataset)} images, size {dataset[0][0].size}, no overlap between parts")
    print(f"{'class':22s} {'test':>5s} {'val':>5s} {'pool':>6s}")
    for c, name in enumerate(dataset.classes):
        test, val, pool = [(labels[split[part]] == c).sum() for part in ("test", "val", "pool")]
        print(f"{name:22s} {test:5d} {val:5d} {pool:6d}")
    print(f"{'total':22s} {len(split['test']):5d} {len(split['val']):5d} {len(split['pool']):6d}")
