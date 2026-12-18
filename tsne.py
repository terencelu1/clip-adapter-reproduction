"""t-SNE of EuroSAT test features (Fig. 6 of the paper, without CoOp):
(a) zero-shot CLIP, (b) CLIP-Adapter w/o residual (alpha=1), (c) CLIP-Adapter."""
import argparse
import os

import matplotlib
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

from clip_adapter.models import slug  # noqa: E402
from clip_adapter.train import FeatureSet, train_adapter  # noqa: E402
from extract_features import FEATURE_DIR  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="RN50")
    p.add_argument("--dataset", default="eurosat")
    p.add_argument("--alpha", type=float, default=0.6, help="residual ratio for panel (c)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-points", type=int, default=4000)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fs = FeatureSet(os.path.join(FEATURE_DIR, slug(args.backbone), f"{args.dataset}.pt"), device)
    g = torch.Generator().manual_seed(0)
    keep = torch.randperm(len(fs.test_labels), generator=g)[:args.max_points].to(device)
    x, y = fs.test[keep], fs.test_labels[keep].cpu().numpy()

    panels = [("(a) Zero-shot CLIP", F.normalize(x, dim=-1), None)]
    for title, alpha in [("(b) CLIP-Adapter w/o residual (α=1)", 1.0),
                         (f"(c) CLIP-Adapter (α={args.alpha:g})", args.alpha)]:
        head, _, acc = train_adapter(fs, 16, args.seed, alpha)
        with torch.no_grad():
            panels.append((title, head.image_embed(x), acc))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (title, emb, acc) in zip(axes, panels):
        pts = TSNE(n_components=2, init="pca", random_state=0).fit_transform(emb.cpu().numpy())
        ax.scatter(pts[:, 0], pts[:, 1], c=y, cmap="tab10", s=3)
        ax.set_title(title + (f"\ntest acc {acc:.1f}%" if acc is not None else ""))
        ax.set_xticks([])
        ax.set_yticks([])
    names = fs.f["classnames"]
    handles = [plt.Line2D([], [], marker="o", ls="", c=plt.cm.tab10(i / 9), label=n)
               for i, n in enumerate(names)]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = os.path.join(HERE, "results", "figs", f"tsne_{args.dataset}_{slug(args.backbone)}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
