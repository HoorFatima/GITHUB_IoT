"""
_common.py — Shared utilities for all figure generation scripts.

Every plot_figXX.py imports from here.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT     = Path(__file__).resolve().parent.parent.parent   # ids-benchmark/
DATA_DIR = ROOT / "data" / "processed"
MET_DIR  = ROOT / "results" / "metrics"
MOD_DIR  = ROOT / "results" / "models"
CHK_DIR  = ROOT / "results" / "checkpoints"
PFIG_DIR = ROOT.parent / "paper" / "figures"             # paper/figures/
INT_DIR  = ROOT / "results" / "figures"                  # internal figures

# ── Matplotlib style ─────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":          "DejaVu Sans",
    "font.size":            11,
    "axes.titlesize":       12,
    "axes.labelsize":       11,
    "xtick.labelsize":      10,
    "ytick.labelsize":      10,
    "legend.fontsize":      10,
    "legend.title_fontsize":10,
    "figure.dpi":           150,
    "savefig.dpi":          300,
    "savefig.bbox":         "tight",
    "savefig.pad_inches":   0.06,
    "axes.spines.top":      False,
    "axes.spines.right":    False,
    "axes.grid":            True,
    "grid.alpha":           0.3,
    "grid.linestyle":       "--",
})

PAL = plt.cm.tab10(np.linspace(0, 1, 10))

# ── Model labels ─────────────────────────────────────────────────────────────
MODEL_STEMS = [
    "xgboost", "rf", "lgbm", "extratrees", "dt",
    "svm", "lr", "nb", "adaboost",
    "bilstm", "cnn_lstm", "cnn1d", "mlp", "autoencoder",
]
MODEL_LABELS = {
    "xgboost":    "XGBoost",
    "rf":         "RF",
    "lgbm":       "LightGBM",
    "extratrees": "ExtraTrees",
    "dt":         "DT",
    "svm":        "SVM",
    "lr":         "LR",
    "nb":         "NB",
    "adaboost":   "AdaBoost",
    "bilstm":     "BiLSTM",
    "cnn_lstm":   "CNN-LSTM",
    "cnn1d":      "CNN-1D",
    "mlp":        "MLP",
    "autoencoder":"Autoencoder",
}
DEEP_MODELS = {"BiLSTM", "CNN-LSTM", "CNN-1D", "MLP", "Autoencoder"}

# ── Helpers ───────────────────────────────────────────────────────────────────
def load_json(name: str) -> dict | list:
    """Load a JSON file from the metrics directory."""
    return json.loads((MET_DIR / name).read_text())


def load_splits(experiment: str) -> dict:
    """Load train/val/test numpy splits + metadata for an experiment."""
    d = DATA_DIR / experiment
    meta = json.loads((d / "metadata.json").read_text())
    return {
        "X_train": np.load(d / "X_train.npy"),
        "X_val":   np.load(d / "X_val.npy"),
        "X_test":  np.load(d / "X_test.npy"),
        "y_train": np.load(d / "y_train.npy"),
        "y_val":   np.load(d / "y_val.npy"),
        "y_test":  np.load(d / "y_test.npy"),
        "class_names":    meta["class_names"],
        "feature_names":  meta.get("feature_names", []),
    }


def savefig(stem: str) -> None:
    """Save current figure to both paper/figures/ and results/figures/ as PDF + PNG."""
    for d in (PFIG_DIR, INT_DIR):
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            p = d / f"{stem}.{ext}"
            plt.savefig(p)
            print(f"  Saved: {p}")
    plt.close()
