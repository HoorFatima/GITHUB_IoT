"""Fit/predict one model by name for the v3 validity experiments: v2 classical configs, or the v2 deep MLP."""
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))

MODELS = ("xgboost", "rf", "lgbm", "mlp")   # tree bagging, two boosting libraries, a neural network


def fit_predict(name: str, Xtr, ytr, Xval, yval, X_eval: list, seed: int, cfg: dict, n_classes: int):
    """-> (list of predicted label arrays, one per X_eval, train seconds)."""
    t0 = time.time()
    if name == "mlp":
        import torch
        from models.deep import DEVICE, get_loaders, get_model, train_model
        torch.manual_seed(seed)
        m = get_model("mlp", Xtr.shape[1], n_classes)
        tl, vl = get_loaders(Xtr, ytr, Xval, yval, batch_size=cfg["training"]["dl_batch_size"])
        train_model(m, tl, vl, epochs=cfg["training"]["dl_epochs"], device=DEVICE)
        m.eval()

        def pred(X):
            out = []
            with torch.no_grad():
                for i in range(0, len(X), 8192):
                    out.append(m(torch.as_tensor(X[i:i + 8192], dtype=torch.float32, device=DEVICE)).argmax(1).cpu().numpy())
            return np.concatenate(out) if out else np.zeros(0, int)
        tt = time.time() - t0
        return [pred(X) for X in X_eval], tt
    from models.classical import get_model
    m = get_model(name, seed=seed)
    m.fit(Xtr, ytr)
    tt = time.time() - t0
    return [np.asarray(m.predict(X)).ravel().astype(int) for X in X_eval], tt
