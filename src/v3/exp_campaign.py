"""
E-A: is malware from a capture campaign the model never saw still detected?

In CIC-YNU-IoTMal2026 all Benign runs are from Jan 2026, all malware from Apr-Dec 2025 (every architecture), so a
benign/malware model may separate campaigns, not behaviour. Here every malware hash of one campaign is held out
of train/val/test (cleaners fitted without it), and scored by models trained on the other campaign + Benign:

  mipsel_jun_to_sep : train Jun-2025 malware + Benign; score Sep-2025 hashes (14 Mirai, 1 Agent, 883 Unknown)
  arm_apr_to_jun    : train Apr-2025 malware + Benign; score Jun-2025 hashes (767 Mirai, 21 DarkNexus, 9 Generic, ...)
  arm_jun_to_apr    : the reverse

Unknown-labelled hashes are malware of unattributed family: used only as held-out malware, never trained on.
Unknown hashes of the TRAINING campaign are scored too ("unnamed_train_campaign"): same period as the training malware,
but no family name. Detected like named malware there -> a drop on the other campaign is due to the period, not the label.
Per held-out hash (majority vote over its flows): detected = predicted class != Benign; family recall for families
seen in training. In-campaign test hashes give the reference rates. No SMOTE (validity test, smaller train set).

  python src/v3/exp_campaign.py --seeds 42,43 [--scenarios ...] [--smoke]
Output: results/v3/metrics/campaign_<scenario>_s<seed>.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_sandbox import CONDITIONS, ROOT, build_heldout, scores  # noqa: E402
from models_v3 import MODELS, fit_predict  # noqa: E402
from preprocess_v3 import build, finish, load_pcap, load_sar  # noqa: E402
from utils import load_config, set_seed  # noqa: E402
from caos.metrics import to_hash_level  # noqa: E402

ARM_DIR = ROOT.parent / "Dataset" / "arm" / "Parquet Format"
SCENARIOS = {
    "mipsel_jun_to_sep": ("mipsel", ("2025-06",), ("2025-09",)),
    "arm_apr_to_jun": ("arm", ("2025-04",), ("2025-06",)),
    "arm_jun_to_apr": ("arm", ("2025-06",), ("2025-04",)),
}
BENIGN_MONTH = "2026-01"
# shortcut: RF and MLP only on two feature sets (compute); XGBoost and LightGBM on all four
MODEL_CONDS = {"xgboost": ("full", "no_hoststate", "behaviour", "pcap"), "lgbm": ("full", "no_hoststate", "behaviour", "pcap"),
               "rf": ("full", "behaviour"), "mlp": ("full", "behaviour")}


def load_arch(cfg, arch):
    paths = {"mipsel": (cfg["data"]["pcap_path"], cfg["data"]["sar_path"]),
             "arm": (str(ARM_DIR / "pcap.parquet"), str(ARM_DIR / "sar.parquet"))}[arch]
    pcap = load_pcap(paths[0], [])                     # keep Unknown: needed as held-out malware
    sar, hmeta = load_sar(paths[1], [])
    hmeta["month"] = hmeta["capture_start"].dt.strftime("%Y-%m")
    return pcap, sar, hmeta


def unseen_rates(pred, labels, names) -> dict:
    """Runs the model never saw, one prediction per run: share called malware, in total and per true label."""
    pred, labels, ben = np.asarray(pred), np.asarray(labels), names.index("Benign")
    per = {}
    for fl in sorted(set(labels)):
        m = labels == fl
        per[fl] = {"n": int(m.sum()), "detected_as_malware": float(np.mean(pred[m] != ben)),
                   "own_family_recall": float(np.mean(pred[m] == names.index(fl))) if fl in names else None}
    return {"n_hashes": int(len(pred)), "detected_as_malware": float(np.mean(pred != ben)), "per_label": per,
            "pred_counts": {names[int(k)]: int(v) for k, v in zip(*np.unique(pred, return_counts=True))}}


def run(cfg, seed, tables, scenario, smoke=False):
    arch, train_m, held_m = SCENARIOS[scenario]
    pcap, sar, hmeta = tables
    month = hmeta.set_index("Hash")["month"]
    lab = hmeta.set_index("Hash")["label"]
    drop = set(cfg["data"]["drop_labels"])
    train_h = set(month.index[month.isin(train_m + (BENIGN_MONTH,)) & ~lab.isin(drop)])
    held_h = set(month.index[month.isin(held_m) & (lab != "Benign")])
    ctrl_h = set(month.index[month.isin(train_m) & lab.isin(drop)])
    assert not train_h & (held_h | ctrl_h)
    ptr = pcap[pcap["Hash"].isin(train_h)]
    d = build(cfg, seed, "fusion", (ptr, sar, hmeta))
    seen = set(d["hash_train"]) | set(d["hash_val"]) | set(d["hash_test"])
    assert not seen & (held_h | ctrl_h), "held-out campaign or unnamed hash inside train/val/test"
    names, feats = d["class_names"], d["feature_names"]
    ben = names.index("Benign")
    with_sar = pcap["Hash"].isin(set(sar["Hash"]))
    held, ctrl = (build_heldout(d, pcap[pcap["Hash"].isin(h) & with_sar], sar) for h in (held_h, ctrl_h))

    out = {"scenario": scenario, "arch": arch, "seed": seed, "class_names": names,
           "n_heldout_hashes": int(len(set(held["hash"]))), "results": {}}
    for mname in (("xgboost",) if smoke else MODELS):
        for cond in MODEL_CONDS[mname]:
            cols = [i for i, c in enumerate(feats) if CONDITIONS[cond](c)]
            sub = dict(d)
            for k in ("train", "val", "test"):
                sub[f"X_{k}"] = d[f"X_{k}"][:, cols]
            f = finish(sub, cfg, seed, "none")
            Xh, Xc = (f["scaler"].transform(u["X"][:, cols]) if f["scaler"] is not None else u["X"][:, cols]
                      for u in (held, ctrl))
            if smoke:
                keep = np.concatenate([np.flatnonzero(f["y_train"] == c)[::50] for c in np.unique(f["y_train"])])
                f["X_train"], f["y_train"] = f["X_train"][keep], f["y_train"][keep]
            (pt, ph, pc), tt = fit_predict(mname, f["X_train"], f["y_train"], f["X_val"], f["y_val"],
                                       [f["X_test"], Xh, Xc], seed, cfg, len(names))
            r = scores(f["y_test"], pt, f["hash_test"], names)
            yh, phs, _ = to_hash_level(f["y_test"], pt, f["hash_test"])
            mal = yh != ben
            r["in_campaign_malware_detect_rate"] = float(np.mean(phs[mal] != ben))
            r["in_campaign_benign_specificity"] = float(np.mean(phs[~mal] == ben))
            for key, p, u in (("heldout", ph, held), ("unnamed_train_campaign", pc, ctrl)):
                _, hh_pred, hh = to_hash_level(np.zeros(len(p), int), p, u["hash"])
                r[key] = unseen_rates(hh_pred, lab.loc[hh], names)
            r.update(n_features=len(cols), train_s=round(tt, 1))
            out["results"][f"{mname}/{cond}"] = r
            print(f"  [{scenario} s{seed} {mname}/{cond}] in-camp detect={r['in_campaign_malware_detect_rate']:.3f} "
                  f"held-out detect={r['heldout']['detected_as_malware']:.3f} "
                  f"unnamed same campaign={r['unnamed_train_campaign']['detected_as_malware']:.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--results-root", default=str(ROOT / "results" / "v3"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = load_config(str(ROOT / "config.yaml"))
    out_dir = Path(a.results_root) / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    for sc in a.scenarios.split(","):
        arch = SCENARIOS[sc][0]
        for seed in [int(s) for s in a.seeds.split(",")]:
            dst = out_dir / f"campaign_{sc}_s{seed}.json"
            if dst.exists():
                print(f"skip {dst}"); continue
            if arch not in cache:
                cache = {arch: load_arch(cfg, arch)}          # one architecture in memory at a time
            set_seed(seed)
            res = run(cfg, seed, cache[arch], sc, a.smoke)
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
            tmp.replace(dst)


if __name__ == "__main__":
    main()
