"""Run the frozen CLIP encoders once and cache the features.

Both CLIP encoders are frozen in CLIP-Adapter, so their outputs never change
during training. We compute them once here; training then only touches the
small adapter and takes seconds.

To keep the data augmentation of the paper (random resized crop + flip,
redone every epoch), each few-shot training image is encoded under
`--views` random augmentations; training picks one view per image per step.

Output: <feature_dir>/<backbone>/<dataset>.pt
"""
import argparse
import os
import time

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from clip_adapter.data import DATA_ROOT, DATASETS, few_shot, load_split
from clip_adapter.models import load_clip, slug

FEATURE_DIR = os.environ.get("CLIP_ADAPTER_FEATURES", os.path.join(DATA_ROOT, "features"))
SHOTS = [1, 2, 4, 8, 16]
SEEDS = [1, 2, 3]


class ImageList(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB"))


def train_transform(preprocess):
    """CoOp-style augmentation: random resized crop to 224x224 + horizontal flip."""
    normalize = [t for t in preprocess.transforms if isinstance(t, T.Normalize)][0]
    return T.Compose([
        T.RandomResizedCrop(224, scale=(0.08, 1.0),
                            interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        normalize,
    ])


@torch.no_grad()
def encode(model, paths, transform, device, batch_size, workers):
    loader = DataLoader(ImageList(paths, transform), batch_size=batch_size,
                        num_workers=workers, shuffle=False)
    out = []
    for x in loader:
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(model.encode_image(x.to(device)).float().cpu())
    return torch.cat(out)


@torch.no_grad()
def encode_text(model, tokenizer, classnames, template, device):
    prompts = [template.format(c) for c in classnames]
    tokens = tokenizer(prompts).to(device)
    return model.encode_text(tokens).float().cpu()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbones", nargs="+", default=["RN50", "ViT-B/32", "ViT-B/16"])
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--views", type=int, default=10, help="augmented views per training image")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    for backbone in args.backbones:
        model, preprocess, tokenizer = load_clip(backbone, device)
        aug = train_transform(preprocess)
        for name in args.datasets:
            out_path = os.path.join(FEATURE_DIR, slug(backbone), f"{name}.pt")
            if os.path.exists(out_path) and not args.overwrite:
                print(f"skip {out_path} (exists)")
                continue
            t0 = time.time()
            splits, classnames = load_split(name)

            # every training / validation image any (shots, seed) pair will use
            train_idx = sorted({i for k in SHOTS for s in SEEDS
                                for i in few_shot(splits["train"], k, s)})
            val_idx = sorted({i for k in SHOTS for s in SEEDS
                              for i in few_shot(splits["val"], min(k, 4), s)})
            train_paths = [splits["train"][i][0] for i in train_idx]

            views = torch.stack([encode(model, train_paths, aug, device,
                                        args.batch_size, args.workers)
                                 for _ in range(args.views)], dim=1)  # [n, V, D]
            feats = {
                "backbone": backbone,
                "dataset": name,
                "classnames": classnames,
                "template": DATASETS[name]["template"],
                "text": encode_text(model, tokenizer, classnames,
                                    DATASETS[name]["template"], device),
                "train_idx": train_idx,
                "train_labels": torch.tensor([splits["train"][i][1] for i in train_idx]),
                "train_center": encode(model, train_paths, preprocess, device,
                                       args.batch_size, args.workers),
                "train_views": views.half(),
                "val_idx": val_idx,
                "val_labels": torch.tensor([splits["val"][i][1] for i in val_idx]),
                "val": encode(model, [splits["val"][i][0] for i in val_idx], preprocess,
                              device, args.batch_size, args.workers),
                "test_labels": torch.tensor([l for _, l in splits["test"]]),
                "test": encode(model, [pth for pth, _ in splits["test"]], preprocess,
                               device, args.batch_size, args.workers),
            }
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            torch.save(feats, out_path)
            print(f"{backbone:9s} {name:11s} train={len(train_idx)}x{args.views} "
                  f"val={len(val_idx)} test={len(splits['test'])} "
                  f"({time.time() - t0:.0f}s) -> {out_path}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
