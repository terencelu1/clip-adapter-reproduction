"""Run the reproduction experiments on cached features; rows go to results/results.csv.

  fewshot    zero-shot / linear probe / CLIP-Adapter, 1-16 shots, alpha grid (Fig. 3, Table 6, Table 8)
  variants   visual / text / both adapters, 16 shots (Fig. 5)
  reduction  bottleneck size D/2 ... D/32, 16 shots (Table 5)

Results already in the CSV are skipped, so an interrupted run can be resumed.
"""
import argparse
import csv
import os
import sys
import time

import torch

from clip_adapter.config import FEATURE_DIR, RESULTS_DIR, SEEDS, SHOTS
from clip_adapter.data import DATASETS
from clip_adapter.models import slug
from clip_adapter.train import FeatureSet, linear_probe, train_adapter, zero_shot

RESULTS = os.path.join(RESULTS_DIR, "results.csv")
FIELDS = ["experiment", "backbone", "dataset", "shots", "seed", "method", "variant",
          "alpha", "reduction", "val_acc", "test_acc"]
ALPHAS = [0.2, 0.4, 0.6, 0.8, 1.0]  # alpha = 0 is zero-shot CLIP, no training


def key(row):
    return tuple(str(row[k]) for k in FIELDS[:9])


def load_done():
    if not os.path.exists(RESULTS):
        return set()
    with open(RESULTS, newline="", encoding="utf-8") as f:
        return {key(r) for r in csv.DictReader(f)}


def writer():
    new = not os.path.exists(RESULTS)
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    f = open(RESULTS, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    return f, w


def main():
    p = argparse.ArgumentParser()
    p.add_argument("experiment", choices=["fewshot", "variants", "reduction"])
    p.add_argument("--backbones", nargs="+", default=["RN50", "ViT-B/32", "ViT-B/16"])
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--shots", nargs="+", type=int, default=SHOTS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--alphas", nargs="+", type=float, default=ALPHAS)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--deadline", help="stop cleanly at this local time, HH:MM (resume later)")
    args = p.parse_args()

    stop_at = None
    if args.deadline:
        import datetime as dt
        now = dt.datetime.now()
        h, m = map(int, args.deadline.split(":"))
        stop_at = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if stop_at <= now:
            stop_at += dt.timedelta(days=1)

    def past_deadline():
        import datetime as dt
        return stop_at is not None and dt.datetime.now() >= stop_at

    device = "cuda" if torch.cuda.is_available() else "cpu"
    done = load_done()
    f, w = writer()

    def emit(**row):
        row = {k: row.get(k, "") for k in FIELDS}
        row["experiment"] = args.experiment
        if key(row) in done:
            return False
        w.writerow(row)
        f.flush()
        done.add(key(row))
        return True

    def todo(**row):
        row = {k: row.get(k, "") for k in FIELDS}
        row["experiment"] = args.experiment
        return key(row) not in done

    shots_list = args.shots if args.experiment == "fewshot" else [16]
    for backbone in args.backbones:
        for name in args.datasets:
            fs = FeatureSet(os.path.join(FEATURE_DIR, slug(backbone), f"{name}.pt"), device)
            t0 = time.time()
            base = dict(backbone=backbone, dataset=name)
            if args.experiment == "fewshot":
                zs = zero_shot(fs)
                for seed in args.seeds:
                    emit(**base, shots=0, seed=seed, method="zero-shot", alpha=0, test_acc=f"{zs:.2f}")
            for shots in shots_list:
                for seed in args.seeds:
                    r = dict(base, shots=shots, seed=seed)
                    if args.experiment == "fewshot" and todo(**r, method="linear-probe"):
                        v, t = linear_probe(fs, shots, seed)
                        emit(**r, method="linear-probe", val_acc=f"{v:.2f}", test_acc=f"{t:.2f}")
                    variants = ["visual", "text", "both"] if args.experiment == "variants" else ["visual"]
                    reductions = [2, 4, 8, 16, 32] if args.experiment == "reduction" else [4]
                    for variant in variants:
                        for red in reductions:
                            for alpha in args.alphas:
                                row = dict(r, method="clip-adapter", variant=variant,
                                           alpha=alpha, reduction=red)
                                if not todo(**row):
                                    continue
                                if past_deadline():
                                    print("deadline reached, stopping (rerun to resume)", flush=True)
                                    f.close()
                                    sys.exit(3)
                                _, v, t = train_adapter(fs, shots, seed, alpha, variant=variant,
                                                        reduction=red, lr=args.lr)
                                emit(**row, val_acc=f"{v:.2f}", test_acc=f"{t:.2f}")
            print(f"{args.experiment} {backbone} {name} done in {time.time() - t0:.0f}s", flush=True)
    f.close()


if __name__ == "__main__":
    main()
