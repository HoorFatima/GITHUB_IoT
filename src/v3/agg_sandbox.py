"""
Aggregate results/v3/metrics/sandbox_<model>_s<seed>.json over seeds: mean, SD, 95% t-CI per task x condition.
Paired deltas vs the 'full' condition (Wilcoxon over seeds) for the headline keys.

  python src/v3/agg_sandbox.py [--model xgboost] [--results-root results/v3]
Output: results/v3/metrics/sandbox_<model>_agg.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats_v3 import t_ci  # noqa: E402

KEYS = {"flow_f1_eval": ("f1_eval",), "flow_family_f1": ("family_macro_f1",),
        "hash_f1_eval": ("hash", "f1_eval"), "hash_family_f1": ("hash", "family_macro_f1"),
        "flow_benign_f1": ("per_class_f1", "Benign"), "hash_benign_f1": ("hash", "per_class_f1", "Benign"),
        "sep_hash_recall_mirai": ("september_mirai", "hash_recall_mirai"),
        "sep_flow_recall_mirai": ("september_mirai", "flow_recall_mirai")}


def get(d, path):
    for p in path:
        if not isinstance(d, dict) or d.get(p) is None:
            return None
        d = d[p]
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="xgboost")
    ap.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results" / "v3"))
    a = ap.parse_args()
    mdir = Path(a.results_root) / "metrics"
    runs = sorted((json.loads(p.read_text(encoding="utf-8")) for p in mdir.glob(f"sandbox_{a.model}_s*.json")),
                  key=lambda r: r["seed"])
    assert runs, f"no sandbox_{a.model}_s*.json in {mdir}"
    out = {"model": a.model, "seeds": [r["seed"] for r in runs], "tasks": {}}
    for task in runs[0]["tasks"]:
        conds = runs[0]["tasks"][task]["conditions"]
        tout = {}
        for c in conds:
            rs = [r["tasks"][task]["conditions"][c] for r in runs]
            co = {"n_features": sorted({x["n_features"] for x in rs})}
            for k, path in KEYS.items():
                v = [get(x, path) for x in rs]
                if all(x is not None for x in v):
                    co[k] = t_ci(v)
                    if c != "full":
                        full = [get(r["tasks"][task]["conditions"]["full"], path) for r in runs]
                        d = np.array(v) - np.array(full)
                        co[k]["delta_vs_full"] = t_ci(d)
                        co[k]["wilcoxon_p_vs_full"] = (float(stats.wilcoxon(d).pvalue)
                                                       if len(d) >= 5 and np.any(d != 0) else None)
            sep = [get(x, ("september_mirai", "hash_pred_counts")) for x in rs]
            if all(s is not None for s in sep):
                co["sep_hash_pred_counts_total"] = dict(sum((Counter(s) for s in sep), Counter()))
            tout[c] = co
        out["tasks"][task] = tout
    # E-F: prediction-level agreement between conditions (saved by exp_sandbox for seeds run after 2026-12-12)
    pdir = Path(a.results_root) / "sandbox_preds"
    agree = {}
    for r in runs:
        d = pdir / f"{a.model}_s{r['seed']}"
        for task in runs[0]["tasks"]:
            fs = {c: d / f"{task}_{c}.npz" for c in ("behaviour", "sar", "full")}
            if all(f.exists() for f in fs.values()):
                p = {c: np.load(f, allow_pickle=True)["pred"] for c, f in fs.items()}  # own output files
                agree.setdefault(task, []).append({"seed": r["seed"],
                                                   "behaviour_vs_sar": float(np.mean(p["behaviour"] == p["sar"])),
                                                   "behaviour_vs_full": float(np.mean(p["behaviour"] == p["full"]))})
    out["prediction_agreement"] = agree
    dst = mdir / f"sandbox_{a.model}_agg.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{len(runs)} seeds -> {dst}")
    for task, tout in out["tasks"].items():
        for c, co in tout.items():
            f = lambda k: "%.3f±%.3f" % (co[k]["mean"], co[k]["sd"]) if k in co else "  -  "
            print(f"  {task:8s} {c:13s} flowEVAL {f('flow_f1_eval')} hashFam {f('hash_family_f1')} "
                  f"benign {f('flow_benign_f1')} sepMirai {f('sep_hash_recall_mirai')}")


if __name__ == "__main__":
    main()
