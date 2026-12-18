"""Turn results/results.csv into tables (results/summary.md) and figures (results/figs/).

Two ways to pick the residual ratio alpha are reported:
  test-best : alpha with the best mean test accuracy (what the paper reports)
  val-picked: alpha chosen per seed on the few-shot validation set (no test peeking)
"""
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIGS = os.path.join(RES, "figs")
NAMES = {"eurosat": "EuroSAT", "dtd": "DTD", "caltech101": "Caltech101"}
ORDER = ["eurosat", "dtd", "caltech101"]
# numbers the paper reports (RN50, 16 shots) to compare against
PAPER = {
    ("RN50", "dtd"): {"zero-shot": 40.72, "clip-adapter": 66.06, "best_alpha": 0.6},
    ("ViT-B/32", "dtd"): {"clip-adapter": 66.37},
    ("ViT-B/16", "dtd"): {"clip-adapter": 70.86},
    ("RN50", "eurosat"): {"clip-adapter": 82.85},
    ("RN50", "caltech101"): {"clip-adapter": 93.43},
}


def load():
    df = pd.read_csv(os.path.join(RES, "results.csv"))
    df["alpha"] = pd.to_numeric(df["alpha"], errors="coerce")
    return df


def adapter_summary(df, by=("backbone", "dataset", "shots")):
    """Mean/std over seeds for test-best and val-picked alpha."""
    ad = df[df.method == "clip-adapter"]
    rows = []
    for k, g in ad.groupby(list(by)):
        mean_by_alpha = g.groupby("alpha").test_acc.mean()
        best_alpha = mean_by_alpha.idxmax()
        picked = g.loc[g.groupby("seed").val_acc.idxmax()]
        rows.append(dict(zip(by, k), test_best=mean_by_alpha.max(),
                         test_best_std=g[g.alpha == best_alpha].test_acc.std(),
                         best_alpha=best_alpha, val_picked=picked.test_acc.mean(),
                         val_picked_std=picked.test_acc.std(),
                         val_alphas="/".join(f"{a:g}" for a in picked.alpha)))
    return pd.DataFrame(rows)


def fewshot_tables(df, out):
    fs = df[df.experiment == "fewshot"]
    ad = adapter_summary(fs)
    zs = fs[fs.method == "zero-shot"].groupby(["backbone", "dataset"]).test_acc.first()
    lp = fs[fs.method == "linear-probe"].groupby(["backbone", "dataset", "shots"]).test_acc.mean()
    for backbone in fs.backbone.unique():
        out.append(f"\n### Few-shot accuracy (%), {backbone}, mean of 3 seeds\n")
        out.append("| Dataset | Method | 1 | 2 | 4 | 8 | 16 |")
        out.append("|---|---|---|---|---|---|---|")
        for name in ORDER:
            sub = ad[(ad.backbone == backbone) & (ad.dataset == name)].set_index("shots")
            if sub.empty:
                continue
            z = zs.get((backbone, name), float("nan"))
            out.append(f"| {NAMES[name]} | Zero-shot CLIP | {z:.2f} | | | | |")
            out.append(f"| | Linear probe | " + " | ".join(
                f"{lp.get((backbone, name, s), float('nan')):.2f}" for s in sub.index) + " |")
            out.append(f"| | CLIP-Adapter (test-best α) | " + " | ".join(
                f"{r.test_best:.2f} (α={r.best_alpha:g})" for r in sub.itertuples()) + " |")
            out.append(f"| | CLIP-Adapter (val-picked α) | " + " | ".join(
                f"{r.val_picked:.2f}" for r in sub.itertuples()) + " |")
    return ad, zs, lp


def fig_fewshot(ad, zs, lp):
    for backbone in ad.backbone.unique():
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for ax, name in zip(axes, ORDER):
            sub = ad[(ad.backbone == backbone) & (ad.dataset == name)].sort_values("shots")
            if sub.empty:
                continue
            ax.plot(sub.shots, sub.test_best, "*-", c="tab:orange", label="CLIP-Adapter (test-best α)")
            ax.plot(sub.shots, sub.val_picked, "o--", c="tab:red", label="CLIP-Adapter (val-picked α)")
            ax.plot(sub.shots, [lp.get((backbone, name, s)) for s in sub.shots], "o-",
                    c="tab:blue", label="Linear probe CLIP")
            ax.scatter([0], [zs.get((backbone, name))], marker="D", c="tab:purple", label="Zero-shot CLIP")
            ax.set_title(f"{NAMES[name]} ({backbone})")
            ax.set_xlabel("labeled training examples per class")
            ax.set_ylabel("accuracy (%)")
            ax.set_xticks([0, 1, 2, 4, 8, 16])
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, f"fewshot_{backbone.replace('/', '-')}.png"), dpi=150)
        plt.close(fig)


def alpha_table(df, out, backbone="RN50"):
    fs = df[(df.experiment == "fewshot") & (df.backbone == backbone)]
    zs = fs[fs.method == "zero-shot"].groupby("dataset").test_acc.first()
    ad = fs[(fs.method == "clip-adapter") & (fs.shots == 16)]
    tab = ad.groupby(["dataset", "alpha"]).test_acc.mean().unstack()
    tab.insert(0, 0.0, zs)
    out.append(f"\n### Residual ratio α vs. accuracy (%), {backbone}, 16 shots (Table 6)\n")
    out.append("| Dataset | " + " | ".join(f"α={a:g}" for a in tab.columns) + " |")
    out.append("|---|" + "---|" * len(tab.columns))
    for name in ORDER:
        if name in tab.index:
            row = tab.loc[name]
            out.append(f"| {NAMES[name]} | " + " | ".join(
                f"**{v:.2f}**" if v == row.max() else f"{v:.2f}" for v in row) + " |")
    out.append("\nPaper (DTD, RN50): α=0 40.72, 0.2 54.59, 0.4 64.84, **0.6 66.06**, 0.8 65.96, 1.0 63.79")

    fig, ax = plt.subplots(figsize=(6, 4))
    for name in ORDER:
        if name in tab.index:
            ax.plot(tab.columns, tab.loc[name], "o-", label=NAMES[name])
    ax.set_xlabel("residual ratio α (0 = zero-shot CLIP, 1 = adapter only)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(f"α sweep, {backbone}, 16 shots")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f"alpha_{backbone.replace('/', '-')}.png"), dpi=150)
    plt.close(fig)


def backbone_table(ad, zs, out):
    sub = ad[ad.shots == 16]
    out.append("\n### Backbones, 16 shots (Table 8)\n")
    out.append("| Backbone | Dataset | Zero-shot | CLIP-Adapter (test-best) | CLIP-Adapter (val-picked) | Paper |")
    out.append("|---|---|---|---|---|---|")
    for r in sub.sort_values(["backbone", "dataset"]).itertuples():
        paper = PAPER.get((r.backbone, r.dataset), {}).get("clip-adapter", "")
        out.append(f"| {r.backbone} | {NAMES[r.dataset]} | {zs.get((r.backbone, r.dataset)):.2f} | "
                   f"{r.test_best:.2f} ± {r.test_best_std:.2f} (α={r.best_alpha:g}) | "
                   f"{r.val_picked:.2f} ± {r.val_picked_std:.2f} | {paper} |")


def variants_table(df, out):
    v = df[df.experiment == "variants"]
    if v.empty:
        return
    s = adapter_summary(v, by=("backbone", "dataset", "variant"))
    out.append("\n### Adapter variants, 16 shots, test-best α (Fig. 5)\n")
    out.append("| Backbone | Dataset | visual | text | both |")
    out.append("|---|---|---|---|---|")
    for (b, d), g in s.groupby(["backbone", "dataset"]):
        g = g.set_index("variant")
        out.append(f"| {b} | {NAMES[d]} | " + " | ".join(
            f"{g.test_best.get(x, float('nan')):.2f}" for x in ["visual", "text", "both"]) + " |")


def reduction_table(df, out):
    r = df[df.experiment == "reduction"]
    if r.empty:
        return
    s = adapter_summary(r, by=("backbone", "dataset", "reduction"))
    out.append("\n### Bottleneck size, 16 shots, test-best α (Table 5)\n")
    out.append("| Backbone | Dataset | D/2 | D/4 | D/8 | D/16 | D/32 |")
    out.append("|---|---|---|---|---|---|---|")
    for (b, d), g in s.groupby(["backbone", "dataset"]):
        g = g.set_index("reduction")
        out.append(f"| {b} | {NAMES[d]} | " + " | ".join(
            f"{g.test_best.get(x, float('nan')):.2f}" for x in [2, 4, 8, 16, 32]) + " |")


def main():
    os.makedirs(FIGS, exist_ok=True)
    df = load()
    out = ["# Reproduction results", "", "Generated by `summarize.py` from `results/results.csv`."]
    ad, zs, lp = fewshot_tables(df, out)
    fig_fewshot(ad, zs, lp)
    for backbone in df.backbone.unique():
        alpha_table(df, out, backbone)
    backbone_table(ad, zs, out)
    variants_table(df, out)
    reduction_table(df, out)
    with open(os.path.join(RES, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
