"""Paths and experiment constants shared by the package and the scripts.

Every path can be overridden with an environment variable.
"""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# datasets (EuroSAT, DTD, Caltech101 and the CoOp split files)
DATA_ROOT = os.environ.get("CLIP_ADAPTER_DATA", r"D:\datasets\clip_adapter")
# open_clip weights
MODEL_DIR = os.environ.get("CLIP_ADAPTER_MODELS", r"D:\models\clip")
# cached CLIP features, one file per backbone and dataset
FEATURE_DIR = os.environ.get("CLIP_ADAPTER_FEATURES", os.path.join(DATA_ROOT, "features"))
# experiment results (results.csv, summary.md, figures/)
RESULTS_DIR = os.environ.get("CLIP_ADAPTER_RESULTS", os.path.join(REPO_ROOT, "results"))
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

# few-shot settings of the paper (CoOp protocol)
SHOTS = [1, 2, 4, 8, 16]
SEEDS = [1, 2, 3]
