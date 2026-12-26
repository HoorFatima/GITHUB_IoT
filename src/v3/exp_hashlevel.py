"""
One row per malware sample (hash): per-hash mean of its PCAP flows + mean of its SAR rows.

  models (E-C): MIPSEL 7-class task with one observation per sample. Same hash split as the flow-level headline
                (hash_group_split sorts unique hashes, so per-hash input gives the identical split per seed);
                cleaners/scaler fitted on training hashes; 9 classical models + MLP; 10 seeds.
  probe  (E-B): within malware, predict the CAPTURE CAMPAIGN from each feature group (repeated stratified 5-fold,
                imputation/scaling fitted inside folds). Pairs: ARM Mirai Apr vs Jun 2025, ARM Unknown Apr vs Jun,
                MIPSEL Mirai Jun vs Sep 2025. AUROC near 1 = the feature group encodes the capture environment.

  python src/v3/exp_hashlevel.py models --seeds 42,...,51
  python src/v3/exp_hashlevel.py probe  --seeds 42,...,51
Output: results/v3/metrics/hashlevel_s<seed>.json, campaign_probe.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_sandbox import BEHAVIOUR_SAR, FAMILIES, HOST_STATE, ROOT, sar_group  # noqa: E402
from exp_campaign import load_arch, unseen_rates  # noqa: E402
from models_v3 import fit_predict  # noqa: E402
from preprocess_v3 import apply_cleaner, fit_cleaner  # noqa: E402
from preprocessing import hash_group_split, scale_features  # noqa: E402
from exp_common import metrics  # noqa: E402
from utils import load_config, set_seed  # noqa: E402

HL_MODELS = ("xgboost", "rf", "extratrees", "dt", "lgbm", "adaboost", "lr", "svm", "nb", "mlp")
GROUPS = {"pcap": lambda c: not c.startswith("sar_"),
          "sar_host_state": lambda c: c.startswith("sar_") and sar_group(c) in HOST_STATE,
          "sar_behaviour": lambda c: c.startswith("sar_") and sar_group(c) in BEHAVIOUR_SAR,
          "sar_all": lambda c: c.startswith("sar_"), "all": lambda c: True}


def hash_table(pcap: pd.DataFrame, sar: pd.DataFrame, hmeta: pd.DataFrame) -> pd.DataFrame:
    """Index Hash; numeric PCAP means + SAR means (raw, uncleaned) + label, month. Only hashes with both modalities."""
    p = pcap.drop(columns=["_label"]).groupby("Hash").mean()
    s = sar.groupby("Hash").mean()
    t = p.join(s, how="inner")
    m = hmeta.set_index("Hash")
    t["_label"] = m.loc[t.index, "label"]
    t["_month"] = m.loc[t.index, "capture_start"].dt.strftime("%Y-%m")
    return t


def run_models(cfg, seed, t, names_order=None, held=None):
    """held: runs of a campaign that is not in t; scored by the same models, never used for fitting."""
    drop = set(cfg["data"]["drop_labels"])
    t = t[~t["_label"].isin(drop)]
    feat = [c for c in t.columns if not c.startswith("_")]
    le = LabelEncoder().fit(t["_label"])
    y = le.transform(t["_label"])
    h = t.index.to_numpy()
    sp = hash_group_split(h, y, cfg["data"]["test_size"], cfg["data"]["val_size"], seed)
    m = {k: np.isin(h, sp[f"h_{k}"]) for k in ("train", "val", "test")}
    cl = fit_cleaner(t.loc[m["train"], feat], cfg["preprocessing"]["correlation_threshold"], seed=seed)
    X = apply_cleaner(t[feat], cl).to_numpy(np.float64)
    Xtr, Xva, Xte, scaler = scale_features(X[m["train"]], X[m["val"]], X[m["test"]], method=cfg["preprocessing"]["scaler"])
    evals = [Xte]
    if held is not None:
        assert not set(held.index) & set(t.index), "withheld run inside train/val/test"
        Xh = apply_cleaner(held[feat], cl).to_numpy(np.float64)
        evals.append(scaler.transform(Xh) if scaler is not None else Xh)
    names = le.classes_.tolist()
    out = {"seed": seed, "n_features": len(cl["keep"]), "n_hashes": {k: int(v.sum()) for k, v in m.items()},
           "test_hashes": sorted(map(str, h[m["test"]])), "results": {}}
    for name in HL_MODELS:
        (p, *ph), tt = fit_predict(name, Xtr, y[m["train"]], Xva, y[m["val"]], evals, seed, cfg, len(names))
        r = metrics(y[m["test"]], p, names, strict=False)
        fam = [names.index(f) for f in FAMILIES if f in names]
        from sklearn.metrics import f1_score
        out["results"][name] = {"f1_eval": r.get("f1_eval"), "f1_macro": r["f1_macro"], "accuracy": r.get("accuracy"),
                                "family_f1": float(f1_score(y[m["test"]], p, labels=fam, average="macro", zero_division=0)),
                                "per_class_f1": r["per_class_f1"], "train_s": round(tt, 2)}
        if held is not None:
            yt, ben, hl = y[m["test"]], names.index("Benign"), held["_label"].to_numpy()
            yh = np.array([names.index(v) if v in names else -1 for v in hl])      # -1: family not in training
            hfam = [i for i in fam if i in yh]
            out["results"][name].update(
                in_campaign_malware_detect_rate=float(np.mean(p[yt != ben] != ben)),
                in_campaign_benign_specificity=float(np.mean(p[yt == ben] == ben)),
                pred_test=p.tolist(), pred_heldout=ph[0].tolist(),            # one per run, in sorted Hash order
                heldout={**unseen_rates(ph[0], hl, names), "families": [names[i] for i in hfam],
                         "family_f1": float(f1_score(yh, ph[0], labels=hfam, average="macro", zero_division=0))})
        print(f"  [hashlevel s{seed}] {name:10s} f1_eval={r.get('f1_eval')}", flush=True)
    return out


PROBES = {"arm_mirai_apr_vs_jun": ("arm", "Mirai", "2025-04", "2025-06"),
          "arm_unknown_apr_vs_jun": ("arm", "Unknown", "2025-04", "2025-06"),
          "mipsel_mirai_jun_vs_sep": ("mipsel", "Mirai", "2025-06", "2025-09")}


def run_probe(t: pd.DataFrame, label: str, m0: str, m1: str, seeds) -> dict:
    s = t[(t["_label"] == label) & t["_month"].isin([m0, m1])]
    y = (s["_month"] == m1).to_numpy(int)
    res = {"n": {m0: int((y == 0).sum()), m1: int((y == 1).sum())}, "groups": {}}
    for g, keep in GROUPS.items():
        cols = [c for c in s.columns if not c.startswith("_") and keep(c)]
        X = s[cols].to_numpy(np.float64)
        aucs = []
        for seed in seeds:
            oof = np.zeros(len(y))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
                clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                    LogisticRegression(max_iter=2000, class_weight="balanced"))
                clf.fit(X[tr], y[tr])                 # imputer/scaler fitted inside the fold
                oof[te] = clf.predict_proba(X[te])[:, 1]
            aucs.append(float(roc_auc_score(y, oof)))
        res["groups"][g] = {"n_features": len(cols), "auroc": aucs,
                            "auroc_mean": float(np.mean(aucs)), "auroc_sd": float(np.std(aucs, ddof=1))}
        print(f"  [probe {label} {m0} vs {m1}] {g:15s} d={len(cols):3d} AUROC={np.mean(aucs):.3f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["models", "probe"])
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--results-root", default=str(ROOT / "results" / "v3"))
    ap.add_argument("--models")
    a = ap.parse_args()
    global HL_MODELS
    if a.models:
        HL_MODELS = tuple(a.models.split(","))
    cfg = load_config(str(ROOT / "config.yaml"))
    seeds = [int(s) for s in a.seeds.split(",")]
    out_dir = Path(a.results_root) / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.what == "models":
        t = hash_table(*load_arch(cfg, "mipsel"))
        for seed in seeds:
            dst = out_dir / f"hashlevel_s{seed}.json"
            if dst.exists():
                print(f"skip {dst}"); continue
            set_seed(seed)
            dst.write_text(json.dumps(run_models(cfg, seed, t), indent=2, default=float), encoding="utf-8")
    else:
        out, tabs = {}, {}
        for name, (arch, label, m0, m1) in PROBES.items():
            if arch not in tabs:
                tabs = {arch: hash_table(*load_arch(cfg, arch))}
            out[name] = run_probe(tabs[arch], label, m0, m1, seeds)
        (out_dir / "campaign_probe.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
