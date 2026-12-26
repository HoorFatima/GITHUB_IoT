"""SHAP for the headline XGBoost (fusion_smart_s<seed>, HEFS-20, default hyper-parameters).

Trains the same model train.py would (HEFS seed = run seed), explains a random test subsample with
shap.TreeExplainer, writes mean |SHAP| per feature (global + per class) to
  results/v2/metrics/shap_xgboost_s<seed>.json   (+ shap_xgboost_s<seed>.npz with the raw values)
Handles both shap return layouts (list of per-class arrays, or one (n, features, classes) array).
"""
import sys
import numpy as np

import exp_common as ec
from features import HEFSSelector
from models.classical import get_model, train_classical
from utils import set_seed, get_logger

log = get_logger("shap_xgb")


def _extra(p):
    p.add_argument("--n-explain", type=int, default=2000, help="test rows to explain (random subsample)")


ARGS = ec.parse("shap_xgboost", kind="smart", extra=_extra)
SEED = ARGS.seed


def main():
    import shap
    cfg = ec.seeded_cfg(SEED)
    D = ec.load_dir(ARGS.data_dir, ARGS.smoke, SEED)
    cn, fn = D["class_names"], D["feat_names"]

    sel = HEFSSelector(cfg, method="hefs", top_k=cfg["feature_selection"]["top_k"], seed=SEED)
    sel.fit(D["X_train"], D["y_train"], feature_names=fn)
    X_tr, X_va, X_te = (sel.transform(D[k]) for k in ("X_train", "X_val", "X_test"))
    names = sel.selected_features_

    set_seed(SEED)
    model = get_model("xgboost", seed=SEED)
    train_classical(model, X_tr, D["y_train"], X_va, D["y_val"])
    mm = ec.metrics(D["y_test"], model.predict(X_te), cn)

    n = min(ARGS.n_explain if not ARGS.smoke else 200, len(X_te))
    idx = np.random.RandomState(SEED).choice(len(X_te), n, replace=False)
    sv = shap.TreeExplainer(model).shap_values(X_te[idx])
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)   # (n, features, classes)
    assert sv.shape[:2] == (n, len(names)), sv.shape
    imp_cls = np.abs(sv).mean(axis=0)            # (features, classes)
    imp = imp_cls.mean(axis=1)                   # global
    order = np.argsort(imp)[::-1]
    out = {
        "seed": SEED, "model": "xgboost", "n_explained": int(n),
        "f1_eval_of_explained_model": mm["f1_eval"], "f1_macro": mm["f1_macro"],
        "features_by_mean_abs_shap": [
            {"feature": names[i], "mean_abs_shap": float(imp[i]),
             "per_class": {cn[c]: float(imp_cls[i, c]) for c in range(imp_cls.shape[1])}}
            for i in order],
        "class_order": cn,
    }
    np.savez_compressed(ARGS.out.with_suffix(".npz"), shap_values=sv, test_idx=idx,
                        features=np.array(names), class_names=np.array(cn))
    ec.save(ARGS, out)   # JSON last: JSON existing == job complete


if __name__ == "__main__":
    main()
