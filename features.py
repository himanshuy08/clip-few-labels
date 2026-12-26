"""Turn images and text into CLIP features. CLIP is frozen: we never train it.

Run: python features.py
"""
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

from data import get_dataset

# Stop the library from downloading a second copy of CLIP in the background.
os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"

MODEL_NAME = "openai/clip-vit-base-patch32"
CACHE_DIR = Path("cache")

# Readable class names (from the CLIP authors' EuroSAT prompts).
CLASS_NAMES = {
    "AnnualCrop": "annual crop land",
    "Forest": "forest",
    "HerbaceousVegetation": "brushland or shrubland",
    "Highway": "highway or road",
    "Industrial": "industrial buildings or commercial buildings",
    "Pasture": "pasture land",
    "PermanentCrop": "permanent crop land",
    "Residential": "residential buildings or homes or apartments",
    "River": "river",
    "SeaLake": "lake or sea",
}

# Chosen before looking at any accuracy.
TEMPLATES = [
    "a satellite photo of {}.",
    "a centered satellite photo of {}.",
    "a satellite image of {}.",
    "an aerial photo of {}.",
    "an overhead view of {}.",
]


class Preprocess:
    """CLIP's own image preparation: resize, crop and normalise."""

    def __init__(self):
        self.processor = CLIPImageProcessor.from_pretrained(MODEL_NAME)

    def __call__(self, image):
        return self.processor(image, return_tensors="pt")["pixel_values"][0]


def load_clip(device="cuda"):
    # eval() = testing mode, not training mode.
    return CLIPModel.from_pretrained(MODEL_NAME, dtype=torch.float32).eval().to(device)


@torch.inference_mode()
def encode_images(model, dataset, batch_size=64):
    """Get one feature (512 numbers, length 1) and one label per image."""
    # Keep the order fixed, so features match the saved split.
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=2, pin_memory=True)
    features, labels = [], []
    for i, (images, targets) in enumerate(loader):
        output = model.get_image_features(pixel_values=images.to(model.device))
        features.append(F.normalize(output, dim=1).cpu())
        labels.append(targets)
        if i % 50 == 0:
            print(f"batch {i + 1} / {len(loader)}", flush=True)
    return {"features": torch.cat(features), "labels": torch.cat(labels)}


def get_image_features():
    """Run CLIP on all images once and save. Next time, just load the file."""
    path = CACHE_DIR / "image_features.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    model, dataset, batch_size = load_clip(), get_dataset(Preprocess()), 64
    while True:
        try:
            result = encode_images(model, dataset, batch_size)
            break
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size //= 2
        # Out of memory: free it and try again with a smaller batch.
        torch.cuda.empty_cache()
        print(f"out of GPU memory, trying batch size {batch_size}")
    CACHE_DIR.mkdir(exist_ok=True)
    torch.save(result, path)
    return result


@torch.inference_mode()
def get_text_features(classes):
    """Get one text feature per class: the average over the 5 templates."""
    path = CACHE_DIR / "text_features.pt"
    prompts = [t.format(CLASS_NAMES[c]) for c in classes for t in TEMPLATES]
    if path.exists():
        saved = torch.load(path, weights_only=True)
        if saved["prompts"] == prompts:  # do not reuse features of old prompts
            return saved["features"]
    model = load_clip()
    tokens = CLIPTokenizerFast.from_pretrained(MODEL_NAME)(
        prompts, padding=True, return_tensors="pt").to(model.device)
    features = F.normalize(model.get_text_features(**tokens), dim=1)
    # Average the 5 templates, then make the length 1 again.
    features = features.view(len(classes), len(TEMPLATES), -1).mean(dim=1)
    features = F.normalize(features, dim=1).cpu()
    CACHE_DIR.mkdir(exist_ok=True)
    torch.save({"features": features, "prompts": prompts}, path)
    return features


if __name__ == "__main__":
    image = get_image_features()
    text = get_text_features(get_dataset().classes)
    print("image features", tuple(image["features"].shape), image["features"].dtype)
    print("text features ", tuple(text.shape), text.dtype)
