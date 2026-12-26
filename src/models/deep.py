"""
deep.py — All PyTorch deep learning models for CIC-YNU-IoTMal 2026 benchmark.

Models:
  - MLP           : Multi-Layer Perceptron (3 hidden layers)
  - CNN1D         : 1D Convolutional Network  ← Professor's Baseline classifier half
  - BiLSTM        : Bidirectional LSTM
  - CNNLSTM       : Hybrid CNN feature extraction → LSTM sequence modelling
  - Autoencoder   : Encoder-Decoder with FC classifier head

Utilities:
  - MalwareDataset(X, y)
  - get_loaders(X_train, y_train, X_val, y_val, batch_size)
  - train_model(model, train_loader, val_loader, ...)
  - evaluate_deep(model, X_test, y_test, class_names, device)
"""

import time
import warnings
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics_common import classification_metrics

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import get_logger, save_json, Timer

warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")

log = get_logger("deep")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ──────────────────────────────────────────────────────────
# Dataset & DataLoader
# ──────────────────────────────────────────────────────────

class MalwareDataset(Dataset):
    """Wraps numpy X, y arrays as a PyTorch Dataset."""
    def __init__(self, X: np.ndarray, y: np.ndarray):
        # NaN/Inf safety
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y.astype(int))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_loaders(X_train: np.ndarray, y_train: np.ndarray,
                X_val: np.ndarray,   y_val:   np.ndarray,
                batch_size: int = 256) -> tuple:
    """Return (train_loader, val_loader)."""
    train_ds = MalwareDataset(X_train, y_train)
    val_ds   = MalwareDataset(X_val,   y_val)
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=0, pin_memory=False)
    return train_loader, val_loader


# ──────────────────────────────────────────────────────────
# Model Architectures
# ──────────────────────────────────────────────────────────

class MLP(nn.Module):
    """
    3-hidden-layer MLP with BatchNorm + Dropout.
    Architecture: Input → 256 → 128 → 64 → num_classes
    """
    def __init__(self, input_dim: int, num_classes: int,
                 hidden: list = None, dropout: float = 0.3):
        super().__init__()
        hidden = hidden or [256, 128, 64]
        layers = []
        prev = input_dim
        for h in hidden:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNN1D(nn.Module):
    """
    1D Convolutional Network — the classifier half of the Professor's Baseline.
    (Khanday et al. 2024 — IJMEMS-23-0442)

    Architecture:
      Input (batch, features) → reshape (batch, 1, features)
      → Conv1d(1→64, k=3) → BN → ReLU → MaxPool(2)
      → Conv1d(64→128, k=3) → BN → ReLU → MaxPool(2)
      → Flatten → FC(512) → Dropout → FC(num_classes)
    """
    def __init__(self, input_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.input_dim = input_dim

        self.conv_block = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

        # Compute flattened dim after convolutions
        self._flat_dim = self._get_flat_dim(input_dim)

        self.classifier = nn.Sequential(
            nn.Linear(self._flat_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def _get_flat_dim(self, input_dim: int) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_dim)
            out   = self.conv_block(dummy)
            return out.numel()

    def forward(self, x):
        # x: (batch, features) → (batch, 1, features)
        x = x.unsqueeze(1)
        x = self.conv_block(x)
        x = x.flatten(1)
        return self.classifier(x)


class BiLSTM(nn.Module):
    """
    Bidirectional LSTM treating each feature as a time step of length 1.
    Architecture:
      Input (batch, features) → reshape (batch, features, 1)
      → BiLSTM(input=1, hidden=128, layers=2)
      → take last hidden state → FC → num_classes
    """
    def __init__(self, input_dim: int, num_classes: int,
                 hidden: int = 128, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, num_classes),   # *2 for bidirectional
        )

    def forward(self, x):
        # x: (batch, features) → (batch, features, 1) — each feature is a timestep
        x = x.unsqueeze(-1)
        out, _ = self.lstm(x)
        # Use last time step output
        out = out[:, -1, :]
        return self.classifier(out)


class CNNLSTM(nn.Module):
    """
    Hybrid: CNN feature extraction → LSTM sequence modelling.
    Architecture:
      Input → (batch,1,features) → Conv1d→BN→ReLU→MaxPool
      → LSTM(128) → FC → num_classes
    """
    def __init__(self, input_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        # After MaxPool: seq_len = input_dim // 2, channels = 64
        # LSTM input: (batch, seq_len, 64)
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = x.unsqueeze(1)                   # (batch, 1, features)
        x = self.cnn(x)                       # (batch, 64, features//2)
        x = x.permute(0, 2, 1)               # (batch, seq, 64) for LSTM
        out, _ = self.lstm(x)
        out = out[:, -1, :]                   # last timestep
        return self.classifier(out)


class Autoencoder(nn.Module):
    """
    Autoencoder with a classifier head on the latent representation.
    Two modes:
      - Training: returns (reconstructed_x, class_logits) — combined loss
      - Inference: returns class_logits only

    Architecture:
      Encoder: input → 128 → 64 → latent_dim
      Decoder: latent_dim → 64 → 128 → input
      Classifier head: latent_dim → num_classes
    """
    def __init__(self, input_dim: int, num_classes: int,
                 latent_dim: int = 32, dropout: float = 0.3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),        nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, latent_dim), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 128),        nn.ReLU(),
            nn.Linear(128, input_dim),
        )
        self.classifier_head = nn.Linear(latent_dim, num_classes)

    def forward(self, x, return_reconstruction: bool = False):
        z       = self.encoder(x)
        logits  = self.classifier_head(z)
        if return_reconstruction:
            x_hat = self.decoder(z)
            return x_hat, logits
        return logits


def get_model(name: str, input_dim: int, num_classes: int) -> nn.Module:
    """Factory: return an uninitialised DL model by name."""
    name = name.lower()
    models = {
        "mlp":        MLP(input_dim, num_classes),
        "cnn1d":      CNN1D(input_dim, num_classes),
        "bilstm":     BiLSTM(input_dim, num_classes),
        "cnn_lstm":   CNNLSTM(input_dim, num_classes),
        "autoencoder": Autoencoder(input_dim, num_classes),
    }
    if name not in models:
        raise ValueError(f"Unknown DL model: '{name}'. Available: {list(models.keys())}")
    return models[name]


# ──────────────────────────────────────────────────────────
# Training Loop
# ──────────────────────────────────────────────────────────

def _train_epoch(model: nn.Module, loader: DataLoader,
                 optimizer, criterion, device: torch.device) -> tuple:
    """One training epoch. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()

        if isinstance(model, Autoencoder):
            x_hat, logits = model(X_batch, return_reconstruction=True)
            recon_loss = F.mse_loss(x_hat, X_batch)
            cls_loss   = criterion(logits, y_batch)
            loss       = cls_loss + 0.3 * recon_loss   # weighted combined loss
        else:
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(y_batch)
        preds       = logits.argmax(dim=1)
        correct    += (preds == y_batch).sum().item()
        total      += len(y_batch)

    return total_loss / total, correct / total


def _eval_epoch(model: nn.Module, loader: DataLoader,
                criterion, device: torch.device) -> tuple:
    """One evaluation epoch. Returns (avg_loss, accuracy, y_pred, y_prob)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_probs = [], []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            if isinstance(model, Autoencoder):
                logits = model(X_batch, return_reconstruction=False)
            else:
                logits = model(X_batch)

            loss = criterion(logits, y_batch)
            total_loss += loss.item() * len(y_batch)

            probs   = F.softmax(logits, dim=1)
            preds   = probs.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total   += len(y_batch)

            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    return total_loss / total, correct / total, y_pred, y_prob


def train_model(model: nn.Module,
                train_loader: DataLoader,
                val_loader:   DataLoader,
                epochs:    int   = 50,
                lr:        float = 1e-3,
                patience:  int   = 7,
                device:    torch.device = None,
                save_path: str = None) -> dict:
    """
    Full training loop with EarlyStopping + ReduceLROnPlateau.
    Returns history dict: {train_loss, train_acc, val_loss, val_acc per epoch}
    """
    device = device or DEVICE
    model  = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
        # verbose removed in PyTorch 2.x
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss  = float("inf")
    best_state     = None
    no_improve     = 0

    log.info(f"  Training {model.__class__.__name__} on {device} | "
             f"epochs={epochs}, lr={lr}, patience={patience}")

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = _train_epoch(model, train_loader, optimizer, criterion, device)
        va_loss, va_acc, _, _ = _eval_epoch(model, val_loader, criterion, device)
        scheduler.step(va_loss)

        history["train_loss"].append(round(tr_loss, 6))
        history["train_acc"].append(round(tr_acc, 6))
        history["val_loss"].append(round(va_loss, 6))
        history["val_acc"].append(round(va_acc, 6))

        if epoch % 5 == 0 or epoch == 1:
            log.info(f"  Epoch {epoch:03d}/{epochs} | "
                     f"train_loss={tr_loss:.4f} acc={tr_acc:.4f} | "
                     f"val_loss={va_loss:.4f} acc={va_acc:.4f}")

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve    = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info(f"  Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
        model = model.to(device)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_path)
        log.info(f"  Best model saved → {save_path}")

    return history


# ──────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────

def evaluate_deep(model: nn.Module, X_test: np.ndarray, y_test: np.ndarray,
                  class_names: list, device: torch.device = None) -> dict:
    """Evaluate a trained DL model on test data. Returns full metrics dict."""
    from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                                  recall_score, roc_auc_score, confusion_matrix)
    device = device or DEVICE
    model  = model.to(device).eval()

    test_ds     = MalwareDataset(X_test, y_test)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)
    criterion   = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    _, acc_val, y_pred, y_prob = _eval_epoch(model, test_loader, criterion, device)
    inf_time = time.perf_counter() - t0

    n_classes   = len(class_names)
    _cm_all = classification_metrics(y_test, y_pred, class_names)
    acc, f1_macro, f1_weighted = _cm_all['accuracy'], _cm_all['f1_macro'], _cm_all['f1_weighted']
    prec_macro, prec_w = _cm_all['precision_macro'], _cm_all['precision_weighted']
    rec_macro, rec_w = _cm_all['recall_macro'], _cm_all['recall_weighted']

    auc = None
    try:
        present_labels = np.unique(y_test)
        n_present = len(present_labels)
        y_prob_present = y_prob[:, present_labels]
        row_sums = y_prob_present.sum(axis=1, keepdims=True)
        zero_mask = (row_sums.squeeze() == 0)
        if zero_mask.any():
            y_prob_present[zero_mask] = 1.0 / n_present
            row_sums = y_prob_present.sum(axis=1, keepdims=True)
        y_prob_present = y_prob_present / row_sums
        auc = float(roc_auc_score(
            y_test, y_prob_present,
            multi_class="ovr", average="macro",
            labels=present_labels
        ))
    except Exception:
        pass
    per_class = _cm_all['per_class_f1']  # label-aligned (was shifted when a class was absent)

    cm = confusion_matrix(y_test, y_pred)
    fp = (cm.sum(axis=0) - np.diag(cm)).astype(float)
    tn = (cm.sum() - (cm.sum(axis=0) + cm.sum(axis=1) - np.diag(cm))).astype(float)
    fpr = float((fp / (fp + tn + 1e-9)).mean())

    metrics = {
        "accuracy":           acc,
        "f1_macro":           f1_macro,
        "f1_weighted":        f1_weighted,
        "precision_macro":    prec_macro,
        "precision_weighted": prec_w,
        "recall_macro":       rec_macro,
        "recall_weighted":    rec_w,
        "roc_auc_macro":      auc,
        "fpr_macro":          fpr,
        "inference_time_s":   float(inf_time),
        "per_class_f1":       per_class,
        "f1_eval": _cm_all['f1_eval'],
        "support": _cm_all['support'],
        "macro_over_classes": _cm_all['macro_over_classes'],
        "_y_pred": np.asarray(y_pred),
    }
    log.info(f"  Test → Acc: {acc:.4f} | F1-macro: {f1_macro:.4f} | "
             f"F1-weighted: {f1_weighted:.4f} | AUC: {auc}")
    return metrics


# ──────────────────────────────────────────────────────────
# Smoke test (2-epoch quick validation of all 5 architectures)
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).parent.parent.parent)   # run from ids-benchmark/

    from utils import load_config, set_seed
    set_seed(42)

    log.info(f"Device: {DEVICE}")
    log.info("Loading preprocessed baseline splits ...")

    X_train = np.load("data/processed/baseline/X_train.npy")
    y_train = np.load("data/processed/baseline/y_train.npy")
    X_val   = np.load("data/processed/baseline/X_val.npy")
    y_val   = np.load("data/processed/baseline/y_val.npy")
    X_test  = np.load("data/processed/baseline/X_test.npy")
    y_test  = np.load("data/processed/baseline/y_test.npy")

    with open("data/processed/baseline/metadata.json") as f:
        meta = json.load(f)
    class_names = meta["class_names"]
    n_classes   = len(class_names)
    input_dim   = X_train.shape[1]

    # Use 5K sample for fast smoke test
    N = 5_000
    rng    = np.random.RandomState(42)
    idx_tr = rng.choice(len(X_train), N, replace=False)
    idx_te = rng.choice(len(X_test),  min(1000, len(X_test)), replace=False)
    Xtr, ytr = X_train[idx_tr], y_train[idx_tr]
    Xte, yte = X_test[idx_te],  y_test[idx_te]

    train_loader, val_loader = get_loaders(Xtr, ytr, Xte, yte, batch_size=128)

    log.info(f"Input dim: {input_dim} | Classes: {n_classes} | "
             f"Train: {Xtr.shape} | Test: {Xte.shape}")

    results = {}
    DL_MODELS = ["mlp", "cnn1d", "bilstm", "cnn_lstm", "autoencoder"]

    for name in DL_MODELS:
        log.info(f"\n  ── Testing DL model: {name} ──")
        model = get_model(name, input_dim, n_classes)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log.info(f"  Parameters: {n_params:,}")

        with Timer() as t:
            history = train_model(
                model, train_loader, val_loader,
                epochs=2, lr=1e-3, patience=5, device=DEVICE,
            )
        train_time = t.elapsed

        metrics = evaluate_deep(model, Xte, yte, class_names, device=DEVICE)
        results[name] = {
            "train_time_s": round(train_time, 2),
            "n_params":     n_params,
            "final_val_acc": history["val_acc"][-1],
            **metrics,
        }
        log.info(f"  [{name}] F1-macro: {metrics['f1_macro']:.4f} | "
                 f"Acc: {metrics['accuracy']:.4f} | "
                 f"Params: {n_params:,} | Train: {train_time:.1f}s")

    save_json(results, "results/metrics/smoke_deep.json")
    log.success(f"\nDL smoke test PASSED — {len(results)} models tested ✓")
    log.info(f"Results → results/metrics/smoke_deep.json")
    log.info(f"Device used: {DEVICE}")

    if DEVICE.type == "cpu":
        log.warning("Running on CPU — GPU will be ~10× faster for full training")
