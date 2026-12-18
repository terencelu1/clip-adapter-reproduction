"""Training and evaluation on cached CLIP features."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from .data import few_shot, load_split
from .models import ClipAdapterHead

# CoOp's schedule: fewer epochs when there are fewer shots
EPOCHS = {1: 50, 2: 100, 4: 100, 8: 200, 16: 200}


class FeatureSet:
    """Cached features of one (backbone, dataset), with few-shot lookups."""

    def __init__(self, path, device):
        f = torch.load(path, map_location="cpu", weights_only=False)
        self.f, self.device = f, device
        self.splits, _ = load_split(f["dataset"])
        self._train_pos = {i: n for n, i in enumerate(f["train_idx"])}
        self._val_pos = {i: n for n, i in enumerate(f["val_idx"])}
        self.text = f["text"].to(device)
        self.test = f["test"].to(device)
        self.test_labels = f["test_labels"].to(device)
        self.num_classes = len(f["classnames"])

    def train(self, shots, seed):
        pos = [self._train_pos[i] for i in few_shot(self.splits["train"], shots, seed)]
        return (self.f["train_views"][pos].float().to(self.device),
                self.f["train_center"][pos].to(self.device),
                self.f["train_labels"][pos].to(self.device))

    def val(self, shots, seed):
        pos = [self._val_pos[i] for i in few_shot(self.splits["val"], min(shots, 4), seed)]
        return self.f["val"][pos].to(self.device), self.f["val_labels"][pos].to(self.device)


def accuracy(logits, labels):
    return (logits.argmax(-1) == labels).float().mean().item() * 100


@torch.no_grad()
def zero_shot(fs):
    logits = 100 * F.normalize(fs.test, dim=-1) @ F.normalize(fs.text, dim=-1).t()
    return accuracy(logits, fs.test_labels)


def linear_probe(fs, shots, seed):
    """Logistic regression on frozen image features (CLIP paper's linear probe);
    the L2 strength C is chosen on the few-shot validation set."""
    from sklearn.linear_model import LogisticRegression

    _, x, y = fs.train(shots, seed)
    vx, vy = fs.val(shots, seed)
    norm = lambda t: F.normalize(t, dim=-1).cpu().numpy()
    x, vx, tx = norm(x), norm(vx), norm(fs.test)
    y, vy, ty = y.cpu().numpy(), vy.cpu().numpy(), fs.test_labels.cpu().numpy()
    best = None
    for c in np.logspace(-2, 4, 7):
        clf = LogisticRegression(C=c, max_iter=1000).fit(x, y)
        v = (clf.predict(vx) == vy).mean() * 100
        if best is None or v > best[0]:
            best = (v, clf)
    return best[0], (best[1].predict(tx) == ty).mean() * 100


def train_adapter(fs, shots, seed, alpha, variant="visual", reduction=4,
                  lr=2e-3, batch_size=32, weight_decay=5e-4, epochs=None):
    """Train CLIP-Adapter with CoOp's optimiser settings (SGD, cosine schedule,
    one warm-up epoch at 1e-5). Returns (head, val_acc, test_acc)."""
    torch.manual_seed(seed)
    views, _, labels = fs.train(shots, seed)
    n, num_views, _ = views.shape
    head = ClipAdapterHead(fs.text, alpha=alpha, reduction=reduction,
                           variant=variant).to(fs.device)
    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    epochs = epochs or EPOCHS[shots]
    steps_per_epoch = math.ceil(n / batch_size)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for epoch in range(epochs):
        # warm-up epoch at a constant 1e-5, then cosine decay (CoOp / Dassl)
        cur = 1e-5 if epoch == 0 else 0.5 * lr * (1 + math.cos(math.pi * (epoch - 1) / (epochs - 1)))
        for group in opt.param_groups:
            group["lr"] = cur
        head.train()
        perm = torch.randperm(n, generator=g)
        view = torch.randint(num_views, (n,), generator=g)  # one random augmentation each
        for s in range(steps_per_epoch):
            idx = perm[s * batch_size:(s + 1) * batch_size]
            x = views[idx.to(fs.device), view[idx].to(fs.device)]
            loss = F.cross_entropy(head(x), labels[idx.to(fs.device)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    head.eval()
    with torch.no_grad():
        vx, vy = fs.val(shots, seed)
        val_acc = accuracy(head(vx), vy)
        test_acc = accuracy(head(fs.test), fs.test_labels)
    return head, val_acc, test_acc
