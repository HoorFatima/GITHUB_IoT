"""
v3: does the model detect malware, or the capture environment?

Facts this design rests on (hash_meta.csv, MIPSEL):
  * Benign: 2,375 hashes captured 2026-01-07..09.  Malware: 2025-06-29 (all DarkNexus/Gafgyt/
    Generic/Rudedevil, 1,469/1,483 Mirai) and 2025-09-22..23 (14 Mirai, 1 Agent).
  * => Benign-vs-malware is confounded with capture campaign; family-vs-family on 2025-06-29 is not.

Per seed, two tasks, each under six feature conditions fixed BEFORE looking at results:
  task "all":      headline 7-class task (v3 leakage-free split). The 14 September Mirai hashes are
                   removed from train/val/test and scored separately (temporal hold-out).
  task "sameday":  only malware hashes captured 2025-06-29 (no Benign) -> family classification
                   that capture campaign cannot explain.
  conditions:      full | no_hoststate (drop SAR interrupts/serial/kernel/filesystems/memory/power)
                   | behaviour (PCAP + SAR network/cpu/process) | pcap | sar | sar_network
Model: XGBoost (v2 config) on v3 data with smart SMOTE, the headline pipeline.

Output: results/v3/metrics/sandbox_s<seed>.json
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

SRC = Path(__file__).resolve().parent.parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, set_seed  # noqa: E402
from exp_common import metrics  # noqa: E402
from caos.metrics import to_hash_level  # noqa: E402
from preprocess_v3 import build, finish, load_tables  # noqa: E402

HOST_STATE = ("interrupts", "serial", "kernel", "filesystems", "memory", "power-management")
BEHAVIOUR_SAR = ("network", "cpu-load", "process-and-context-switch")
FAMILIES = ["DarkNexus", "Gafgyt", "Mirai"]
PRED_DIR = ROOT / "results" / "v3" / "sandbox_preds"


def sar_group(col: str) -> str:
    return re.split(r"[.\[]", col[4:])[0]


CONDITIONS = {
    "full": lambda c: True,
    "no_hoststate": lambda c: not (c.startswith("sar_") and sar_group(c) in HOST_STATE),
    "behaviour": lambda c: not c.startswith("sar_") or sar_group(c) in BEHAVIOUR_SAR,
    "pcap": lambda c: not c.startswith("sar_"),
    "sar": lambda c: c.startswith("sar_"),
    "sar_network": lambda c: c.startswith("sar_") and sar_group(c) == "network",
}


def model(name: str, seed: int):
    if name == "xgboost":
        from models.classical import get_model
        return get_model("xgboost", seed=seed)
    raise ValueError(name)


def scores(y, p, hashes, names) -> dict:
    m = metrics(y, p, names, strict=False)
    fam = [names.index(f) for f in FAMILIES if f in names]
    yh, ph, _ = to_hash_level(y, p, hashes)
    mh = metrics(yh, ph, names, strict=False)
    out = {"f1_eval": m.get("f1_eval"), "f1_macro": m["f1_macro"], "per_class_f1": m["per_class_f1"],
           "family_macro_f1": float(f1_score(y, p, labels=fam, average="macro", zero_division=0)),
           "hash": {"f1_eval": mh.get("f1_eval"), "f1_macro": mh["f1_macro"], "per_class_f1": mh["per_class_f1"],
                    "family_macro_f1": float(f1_score(yh, ph, labels=fam, average="macro", zero_division=0)),
                    "n_hashes": int(len(yh))}}
    return out


def run_task(cfg, seed, tables, task, model_name, sep_hashes):
    pcap, sar, hmeta = tables
    if task == "sameday":
        day = hmeta.set_index("Hash")["capture_start"].dt.strftime("%Y-%m-%d")
        keep = set(day.index[day == "2025-06-29"]) - set(hmeta.loc[hmeta["label"] == "Benign", "Hash"])
        pcap = pcap[pcap["Hash"].isin(keep)]
    else:
        pcap = pcap[~pcap["Hash"].isin(sep_hashes)]
    d = build(cfg, seed, "fusion", (pcap, sar, hmeta))
    names, feats = d["class_names"], d["feature_names"]
    sep = None
    if task == "all" and sep_hashes:            # same cleaners, applied to the held-out September hashes
        sep = build_heldout(d, tables[0][tables[0]["Hash"].isin(sep_hashes)], sar)
    res = {"class_names": names, "n_features": len(feats), "conditions": {}}
    for cond, keepf in CONDITIONS.items():
        cols = [i for i, c in enumerate(feats) if keepf(c)]
        sub = dict(d)
        for k in ("train", "val", "test"):
            sub[f"X_{k}"] = d[f"X_{k}"][:, cols]
        f = finish(sub, cfg, seed, "smart")
        m = model(model_name, seed)
        t0 = time.time()
        m.fit(f["X_train"], f["y_train"])
        tt = time.time() - t0
        p = np.asarray(m.predict(f["X_test"])).ravel()
        r = scores(f["y_test"], p, f["hash_test"], names)
        r.update(n_features=len(cols), train_s=round(tt, 1))
        pdir = PRED_DIR / f"{model_name}_s{seed}"         # kept to compare conditions prediction-by-prediction
        pdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pdir / f"{task}_{cond}.npz", y_test=f["y_test"], pred=p, hash_test=f["hash_test"],
                            cols=np.array([feats[i] for i in cols]))
        if sep is not None:
            Xs = f["scaler"].transform(sep["X"][:, cols]) if f["scaler"] is not None else sep["X"][:, cols]
            ps_ = np.asarray(m.predict(Xs)).ravel()
            _, ph, hh = to_hash_level(np.zeros(len(ps_), int), ps_, sep["hash"])
            r["september_mirai"] = {"n_hashes": int(len(hh)),
                                    "hash_recall_mirai": float(np.mean(ph == names.index("Mirai"))),
                                    "flow_recall_mirai": float(np.mean(ps_ == names.index("Mirai"))),
                                    "hash_pred_counts": {names[int(k)]: int(v) for k, v in
                                                         zip(*np.unique(ph, return_counts=True))}}
        res["conditions"][cond] = r
        print(f"  [{task}/{cond}] feats={len(cols)} f1_eval={r['f1_eval']} fam={r['family_macro_f1']:.4f} "
              f"benign={r['per_class_f1'].get('Benign')} sep={r.get('september_mirai', {}).get('hash_recall_mirai')}",
              flush=True)
    return res


def build_heldout(d, pcap_sep, sar):
    """Apply d's train-fitted cleaners (no refit) to held-out hashes."""
    clp, cls = d["cleaners"]["pcap"], d["cleaners"]["sar"]
    Xp = pcap_sep[clp["keep"]].fillna(clp["medians"]).reset_index(drop=True)
    s = sar[sar["Hash"].isin(set(pcap_sep["Hash"]))]
    sa = s[cls["keep"]].fillna(cls["medians"])
    sa["Hash"] = s["Hash"].values
    agg = sa.groupby("Hash").mean()
    X = pd.concat([Xp, agg.loc[pcap_sep["Hash"].to_numpy()].reset_index(drop=True)], axis=1)
    assert X.columns.tolist() == d["feature_names"]
    return {"X": X.to_numpy(dtype=np.float64), "hash": pcap_sep["Hash"].to_numpy()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--model", default="xgboost")
    ap.add_argument("--results-root", default=str(ROOT / "results" / "v3"))
    a = ap.parse_args()
    cfg = load_config(str(ROOT / "config.yaml"))
    tables = load_tables(cfg)
    hm = tables[2]
    sep = set(hm.loc[(hm["label"] == "Mirai") & (hm["capture_start"].dt.strftime("%Y-%m") == "2025-09"), "Hash"])
    out_dir = Path(a.results_root) / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in [int(s) for s in a.seeds.split(",")]:
        out = out_dir / f"sandbox_{a.model}_s{seed}.json"
        if out.exists():
            print(f"skip {out} (exists)")
            continue
        set_seed(seed)
        res = {"seed": seed, "model": a.model, "september_mirai_hashes": len(sep),
               "tasks": {t: run_task(cfg, seed, tables, t, a.model, sep) for t in ("all", "sameday")}}
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
        tmp.replace(out)
        print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
