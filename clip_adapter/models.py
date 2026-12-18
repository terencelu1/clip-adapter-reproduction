"""Frozen CLIP backbones (OpenAI weights via open_clip) and the adapter."""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_DIR = os.environ.get("CLIP_ADAPTER_MODELS", r"D:\models\clip")

# backbone name used on the command line -> open_clip architecture
BACKBONES = {
    "RN50": "RN50",
    "RN101": "RN101",
    "ViT-B/32": "ViT-B-32",
    "ViT-B/16": "ViT-B-16",
}


def slug(backbone):
    """Folder-safe name, e.g. ViT-B/16 -> ViT-B-16."""
    return backbone.replace("/", "-")


def load_clip(backbone, device):
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        BACKBONES[backbone], pretrained="openai", cache_dir=MODEL_DIR
    )
    tokenizer = open_clip.get_tokenizer(BACKBONES[backbone])
    model.eval().requires_grad_(False).to(device)
    return model, preprocess, tokenizer


class Adapter(nn.Module):
    """Bottleneck adapter, copied from the official clip_adapter.py:
    two bias-free linear layers (D -> D/reduction -> D), ReLU after each."""

    def __init__(self, c_in, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(c_in, c_in // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c_in // reduction, c_in, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.fc(x)


class ClipAdapterHead(nn.Module):
    """CLIP-Adapter on top of cached (frozen) CLIP features.

    variant: "visual" (default in the paper), "text" or "both".
    alpha:   residual ratio; new = alpha * adapter(x) + (1 - alpha) * x,
             exactly as in the official code (alpha=0 is zero-shot CLIP,
             alpha=1 keeps only the adapter output, i.e. "w/o residual").
    """

    def __init__(self, text_features, alpha=0.2, reduction=4, variant="visual",
                 logit_scale=100.0):
        super().__init__()
        dim = text_features.shape[1]
        self.register_buffer("text_features", text_features.float())
        self.alpha = alpha
        self.variant = variant
        self.logit_scale = logit_scale
        self.visual = Adapter(dim, reduction) if variant in ("visual", "both") else None
        self.text = Adapter(dim, reduction) if variant in ("text", "both") else None

    def image_embed(self, x):
        x = x.float()
        if self.visual is not None:
            x = self.alpha * self.visual(x) + (1 - self.alpha) * x
        return F.normalize(x, dim=-1)

    def class_weights(self):
        w = self.text_features
        if self.text is not None:
            w = self.alpha * self.text(w) + (1 - self.alpha) * w
        return F.normalize(w, dim=-1)

    def forward(self, x):
        return self.logit_scale * self.image_embed(x) @ self.class_weights().t()
