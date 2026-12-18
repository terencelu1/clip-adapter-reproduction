"""Datasets, CoOp-style splits and few-shot sampling.

Every dataset is read from the CoOp split file (split_zhou_*.json), so the
train / val / test images are the same ones CoOp and CLIP-Adapter used.
"""
import json
import os
import random
from collections import defaultdict

DATA_ROOT = os.environ.get("CLIP_ADAPTER_DATA", r"D:\datasets\clip_adapter")

# image folder and split file of each dataset, relative to DATA_ROOT
DATASETS = {
    "eurosat": {
        "image_dir": os.path.join("eurosat", "2750"),
        "split": os.path.join("eurosat", "split_zhou_EuroSAT.json"),
        # prompt templates from the official clip_adapter.py (CUSTOM_TEMPLATES)
        "template": "a centered satellite photo of {}.",
    },
    "dtd": {
        "image_dir": os.path.join("dtd", "images"),
        "split": os.path.join("dtd", "split_zhou_DescribableTextures.json"),
        "template": "{} texture.",
    },
    "caltech101": {
        "image_dir": os.path.join("caltech-101", "101_ObjectCategories"),
        "split": os.path.join("caltech-101", "split_zhou_Caltech101.json"),
        "template": "a photo of a {}.",
    },
}


def load_split(name, root=DATA_ROOT):
    """Return (splits, classnames); splits[k] is a list of (path, label)."""
    cfg = DATASETS[name]
    with open(os.path.join(root, cfg["split"]), encoding="utf-8") as f:
        raw = json.load(f)
    image_dir = os.path.join(root, cfg["image_dir"])
    classnames = {}
    splits = {}
    for key in ("train", "val", "test"):
        items = []
        for rel, label, cname in raw[key]:
            items.append((os.path.join(image_dir, rel), int(label)))
            classnames[int(label)] = cname.replace("_", " ")
        splits[key] = items
    names = [classnames[i] for i in range(len(classnames))]
    return splits, names


def few_shot(items, shots, seed):
    """Sample `shots` items per class, as CoOp's generate_fewshot_dataset does."""
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for idx, (_, label) in enumerate(items):
        by_class[label].append(idx)
    picked = []
    for label in sorted(by_class):
        pool = by_class[label]
        picked += rng.sample(pool, shots) if len(pool) >= shots else pool
    return picked
