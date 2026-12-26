"""
Why does PCAP-only XGBoost give a Mirai recall of 0.34 on the 14 September-2025 Mirai runs in exp_sandbox.py but 1.00 in
exp_campaign.py? The two tests differ in SMOTE (smart / none) and in whether the one September Agent run stays in the
training pool (in / out). This 2x2 changes one factor at a time. Cell smart+agent_in repeats exp_sandbox (asserted),
none+agent_out repeats exp_campaign.

  python src/v3/exp_sep_nosmote.py --seeds 42,43     Output: results/v3/metrics/sep_factors_s<seed>.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_sandbox import CONDITIONS, ROOT, build_heldout, model  # noqa: E402
from preprocess_v3 import build, finish, load_tables  # noqa: E402
from utils import load_config, set_seed  # noqa: E402
from caos.metrics import to_hash_level  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default=",".join(map(str, range(42, 52))))
    a = ap.parse_args()
    cfg = load_config(str(ROOT / "config.yaml"))
    pcap, sar, hm = load_tables(cfg)
    sept = hm[(hm["capture_start"].dt.strftime("%Y-%m") == "2025-09") & (hm["label"] != "Benign")]
    mirai, others = set(sept.loc[sept["label"] == "Mirai", "Hash"]), set(sept.loc[sept["label"] != "Mirai", "Hash"])
    print("September runs:", dict(Counter(sept["label"])), flush=True)
    for seed in map(int, a.seeds.split(",")):
        out = ROOT / "results/v3/metrics" / f"sep_factors_s{seed}.json"
        if out.exists():
            print("skip", out); continue
        res = {"seed": seed, "n_mirai": len(mirai), "cells": {}}
        for pool, drop in (("agent_in", mirai), ("agent_out", mirai | others)):
            set_seed(seed)
            d = build(cfg, seed, "fusion", (pcap[~pcap["Hash"].isin(drop)], sar, hm))
            names, cols = d["class_names"], [i for i, c in enumerate(d["feature_names"]) if CONDITIONS["pcap"](c)]
            sep = build_heldout(d, pcap[pcap["Hash"].isin(mirai)], sar)
            sub = dict(d, **{f"X_{k}": d[f"X_{k}"][:, cols] for k in ("train", "val", "test")})
            for smote in ("smart", "none"):
                f = finish(sub, cfg, seed, smote)
                m = model("xgboost", seed)
                m.fit(f["X_train"], f["y_train"])
                p = np.asarray(m.predict(f["scaler"].transform(sep["X"][:, cols]))).ravel()
                _, ph, hh = to_hash_level(np.zeros(len(p), int), p, sep["hash"])
                cnt = Counter(names[int(k)] for k in ph)
                res["cells"][f"{smote}/{pool}"] = {"n": len(hh), "mirai_recall": cnt["Mirai"] / len(hh),
                                                   "detected_as_malware": 1 - cnt["Benign"] / len(hh),
                                                   "pred_counts": dict(cnt)}
                print(seed, smote, pool, res["cells"][f"{smote}/{pool}"], flush=True)
        old = json.loads((ROOT / f"results/v3/metrics/sandbox_xgboost_s{seed}.json").read_text(encoding="utf-8"))
        ref = old["tasks"]["all"]["conditions"]["pcap"]["september_mirai"]["hash_recall_mirai"]
        assert abs(res["cells"]["smart/agent_in"]["mirai_recall"] - ref) < 1e-9, (seed, ref)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
