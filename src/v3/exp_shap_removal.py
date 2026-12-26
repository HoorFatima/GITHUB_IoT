"""
E-D: recursive removal of the most important feature (mean |SHAP| on VALIDATION rows), k = 0..K.
How fast does performance fall when the features the model relies on most are taken away, and which
feature groups (host state vs behaviour vs PCAP) are removed first?

Tasks as in exp_sandbox: "all" (7-class, Sep-2025 Mirai excluded) and "sameday" (29 Jun 2025 malware only).
XGBoost (v2 config), no SMOTE, leakage-free v3 build; SHAP from xgboost's own pred_contribs (TreeSHAP).

  python src/v3/exp_shap_removal.py --seeds 42,...,51 [--k 20]
Output: results/v3/metrics/shap_removal_s<seed>.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_sandbox import ROOT, sar_group, scores  # noqa: E402
from preprocess_v3 import build, finish, load_tables  # noqa: E402
from utils import load_config, set_seed  # noqa: E402
from models.classical import get_model  # noqa: E402


def group(c):
    return sar_group(c) if c.startswith("sar_") else "pcap"


def mean_abs_shap(model, X):
    import xgboost as xgb
    c = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)   # (n, [classes,] d+1)
    c = np.abs(c[..., :-1])
    return c.mean(axis=tuple(range(c.ndim - 1)))


def run(cfg, seed, tables, task, K, sep_hashes):
    pcap, sar, hmeta = tables
    if task == "sameday":
        day = hmeta.set_index("Hash")["capture_start"].dt.strftime("%Y-%m-%d")
        keep = set(day.index[day == "2025-06-29"]) - set(hmeta.loc[hmeta["label"] == "Benign", "Hash"])
        pcap = pcap[pcap["Hash"].isin(keep)]
    else:
        pcap = pcap[~pcap["Hash"].isin(sep_hashes)]
    d = build(cfg, seed, "fusion", (pcap, sar, hmeta))
    f = finish(d, cfg, seed, "none")
    names, feats = d["class_names"], list(d["feature_names"])
    rng = np.random.default_rng(seed)
    vi = rng.choice(len(f["X_val"]), min(5000, len(f["X_val"])), replace=False)
    alive, steps = list(range(len(feats))), []
    for k in range(K + 1):
        m = get_model("xgboost", seed=seed)
        m.fit(f["X_train"][:, alive], f["y_train"])
        p = np.asarray(m.predict(f["X_test"][:, alive])).ravel()
        r = scores(f["y_test"], p, f["hash_test"], names)
        imp = mean_abs_shap(m, f["X_val"][vi][:, alive])
        top = alive[int(np.argmax(imp))]
        steps.append({"k": k, "n_features": len(alive), "f1_eval": r["f1_eval"], "family_f1": r["family_macro_f1"],
                      "hash_f1_eval": r["hash"]["f1_eval"], "hash_family_f1": r["hash"]["family_macro_f1"],
                      "next_removed": feats[top], "next_removed_group": group(feats[top])})
        print(f"  [{task} s{seed}] k={k:2d} famF1(hash)={r['hash']['family_macro_f1']:.3f} next={feats[top]}", flush=True)
        alive.remove(top)
    return {"class_names": names, "steps": steps}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--results-root", default=str(ROOT / "results" / "v3"))
    a = ap.parse_args()
    cfg = load_config(str(ROOT / "config.yaml"))
    tables = load_tables(cfg)
    hm = tables[2]
    sep = set(hm.loc[(hm["label"] == "Mirai") & (hm["capture_start"].dt.strftime("%Y-%m") == "2025-09"), "Hash"])
    out_dir = Path(a.results_root) / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in [int(s) for s in a.seeds.split(",")]:
        dst = out_dir / f"shap_removal_s{seed}.json"
        if dst.exists():
            print(f"skip {dst}"); continue
        set_seed(seed)
        res = {"seed": seed, "tasks": {t: run(cfg, seed, tables, t, a.k, sep) for t in ("all", "sameday")}}
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
        tmp.replace(dst)


if __name__ == "__main__":
    main()
