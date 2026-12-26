"""
v3 statistics over the 10-seed runs (reads train.py checkpoints + v3 hash ids; trains nothing).

Per model x seed:
  flow level  : accuracy, macro-F1, F1-EVAL (Benign, DarkNexus, Gafgyt, Mirai), family macro-F1
                (DarkNexus, Gafgyt, Mirai), per-class F1
  hash level  : the same after majority vote per hash (one malware sample = one observation)
  95% hash-cluster bootstrap CI of flow- and hash-level F1-EVAL (resample hashes, 1000x)
  train_time_s, inference_time_s, device
Per model: mean, SD, 95% t-CI across seeds.
Comparisons: best model vs each other model, paired over seeds (Wilcoxon signed-rank, Holm-adjusted),
mean paired difference with 95% t-CI.

  python src/v3/stats_v3.py --exp fusion_smart [--results-root results/v3]
Output: results/v3/metrics/stats_<exp>.json and stats_<exp>.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
from metrics_common import EVAL_CLASSES  # noqa: E402

FAMILIES = ["DarkNexus", "Gafgyt", "Mirai"]
METRICS = ["accuracy", "f1_macro", "f1_eval", "family_f1"]


def f1_from_confusion(cm: np.ndarray, labels: list) -> float:
    """Macro-F1 over `labels` (class indices) from a confusion matrix cm[true, pred]."""
    tp = np.diag(cm)[labels]
    fp = cm[:, labels].sum(0) - tp
    fn = cm[labels, :].sum(1) - tp
    d = 2 * tp + fp + fn
    return float(np.mean(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)))


def per_hash_counts(y_true, y_pred, hashes, k):
    """(n_hash, k, k) confusion contribution of each hash; hash order = np.unique(hashes)."""
    u, inv = np.unique(hashes, return_inverse=True)
    c = np.zeros((len(u), k, k), dtype=np.int64)
    np.add.at(c, (inv, y_true, y_pred), 1)
    return c


def summarize_level(cnt, names):
    cm = cnt.sum(0)
    ev = [names.index(c) for c in EVAL_CLASSES if c in names]
    fam = [names.index(c) for c in FAMILIES if c in names]
    present = [i for i in range(len(names)) if cm[i].sum() > 0]
    out = {"accuracy": float(np.trace(cm) / cm.sum()), "f1_macro": f1_from_confusion(cm, present),
           "f1_eval": f1_from_confusion(cm, ev), "family_f1": f1_from_confusion(cm, fam)}
    out["per_class_f1"] = {names[i]: f1_from_confusion(cm, [i]) for i in present}
    return out, ev


def bootstrap(cnt, labels, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(cnt)
    vals = [f1_from_confusion(cnt[rng.integers(0, n, n)].sum(0), labels) for _ in range(n_boot)]
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def one_run(npz: Path, js: Path) -> dict:
    meta = json.loads(js.read_text(encoding="utf-8"))
    p = np.load(npz, allow_pickle=False)
    yt, yp, names = p["y_true"].astype(int), p["y_pred"].astype(int), [str(x) for x in p["class_names"]]
    h = np.load(Path(meta["data_dir"]) / "hash_test.npy", allow_pickle=False)
    assert len(h) == len(yt), f"hash ids misaligned: {npz}"
    k = len(names)
    cf = per_hash_counts(yt, yp, h, k)                      # flow level, grouped by hash
    yh = cf.sum(2).argmax(1)                                 # true class per hash
    ph = cf.sum(1).argmax(1)                                 # majority-vote prediction per hash
    ch = np.zeros((len(yh), k, k), dtype=np.int64)
    ch[np.arange(len(yh)), yh, ph] = 1
    flow, ev = summarize_level(cf, names)
    hsh, _ = summarize_level(ch, names)
    flow["f1_eval_ci"], hsh["f1_eval_ci"] = bootstrap(cf, ev), bootstrap(ch, ev)
    return {"seed": meta["seed"], "flow": flow, "hash": hsh, "n_test_flows": int(len(yt)),
            "n_test_hashes": int(len(yh)), "train_time_s": meta.get("train_time_s"),
            "inference_time_s": meta.get("inference_time_s"), "device": meta.get("device"),
            "_per_hash": (np.unique(h), yh, ph, names)}


def pooled_per_sample(rs: list) -> dict:
    """Each test sample's majority-vote outcome pooled over the seeds it was tested in (popped from rs)."""
    rows = []
    for r in rs:
        u, yh, ph, names = r.pop("_per_hash")
        rows.append(pd.DataFrame({"hash": u, "cls": [names[i] for i in yh], "ok": yh == ph}))
    df = pd.concat(rows)
    g = df.groupby(["cls", "hash"])["ok"].agg(["mean", "size"]).reset_index()
    out = {}
    for c, s in g.groupby("cls"):
        out[c] = {"n_distinct_tested": int(len(s)), "tests_per_sample_mean": float(s["size"].mean()),
                  "always_correct": int((s["mean"] == 1).sum()), "never_correct": int((s["mean"] == 0).sum()),
                  "per_sample_accuracy_mean": float(s["mean"].mean())}
    return out


def t_ci(x):
    x = np.asarray(x, float)
    m, s = x.mean(), x.std(ddof=1) if len(x) > 1 else 0.0
    h = stats.t.ppf(0.975, len(x) - 1) * s / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return {"mean": float(m), "sd": float(s), "ci95": [float(m - h), float(m + h)], "n": int(len(x))}


def holm(p: dict) -> dict:
    order = sorted(p, key=p.get)
    adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * p[k]))
        adj[k] = run
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="fusion_smart")
    ap.add_argument("--results-root", default=str(SRC.parent / "results" / "v3"))
    ap.add_argument("--key", default="f1_eval", help="metric used to pick the best model and compare")
    a = ap.parse_args()
    root = Path(a.results_root)
    runs = {}
    for mdir in sorted((root / "checkpoints" / a.exp).iterdir()):
        rs = [one_run(z, next(mdir.glob(f"seed_{z.stem.split('_')[-1]}_run*.json")))
              for z in sorted(mdir.glob("preds_seed_*.npz"))]
        if rs:
            runs[mdir.name] = sorted(rs, key=lambda r: r["seed"])
    per_sample = {m: pooled_per_sample(rs) for m, rs in runs.items()}
    (root / "metrics" / f"stats_{a.exp}_per_sample.json").write_text(json.dumps(per_sample, indent=2), encoding="utf-8")
    nseeds = {m: len(rs) for m, rs in runs.items()}
    if len(set(nseeds.values())) > 1:
        print(f"WARNING: unequal seed counts (interim results; ranking and tests not final): {nseeds}")
    summary, rows = {}, []
    for m, rs in runs.items():
        s = {lvl: {k: t_ci([r[lvl][k] for r in rs]) for k in METRICS} for lvl in ("flow", "hash")}
        for lvl in ("flow", "hash"):
            s[lvl]["f1_eval_bootstrap_ci_mean"] = np.mean([r[lvl]["f1_eval_ci"] for r in rs], 0).tolist()
        s["train_time_s"] = t_ci([r["train_time_s"] for r in rs if r["train_time_s"] is not None])
        s["inference_time_s"] = t_ci([r["inference_time_s"] for r in rs if r["inference_time_s"] is not None])
        s["inference_ms_per_1k_flows"] = float(np.mean([r["inference_time_s"] / r["n_test_flows"] * 1e6 for r in rs
                                                        if r["inference_time_s"] is not None]))
        s["device"] = sorted({str(r["device"]) for r in rs})
        s["seeds"] = [r["seed"] for r in rs]
        summary[m] = s
        rows.append({"model": m, "n_seeds": len(rs), **{f"{lvl}_{k}_{st}": (s[lvl][k][st] if st != "ci95" else
                     "[%.4f, %.4f]" % tuple(s[lvl][k]["ci95"])) for lvl in ("flow", "hash") for k in METRICS
                     for st in ("mean", "sd", "ci95")},
                     "train_s_mean": s["train_time_s"]["mean"], "train_s_sd": s["train_time_s"]["sd"],
                     "infer_s_mean": s["inference_time_s"]["mean"], "device": "/".join(s["device"])})
    best = max(summary, key=lambda m: summary[m]["flow"][a.key]["mean"])
    bv = {r["seed"]: r["flow"][a.key] for r in runs[best]}
    pvals, deltas = {}, {}
    for m, rs in runs.items():
        if m == best:
            continue
        paired = [(bv[r["seed"]], r["flow"][a.key]) for r in rs if r["seed"] in bv]
        d = np.array([x - y for x, y in paired])
        deltas[m] = t_ci(d)
        pvals[m] = float(stats.wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else 1.0
    adj = holm(pvals)
    comp = {m: {"delta_best_minus_model": deltas[m], "wilcoxon_p": pvals[m], "holm_p": adj[m]} for m in pvals}
    out = root / "metrics"
    (out / f"stats_{a.exp}.json").write_text(json.dumps({"exp": a.exp, "key": a.key, "best": best, "models": summary,
                                                          "vs_best": comp, "runs": runs}, indent=2), encoding="utf-8")
    pd.DataFrame(rows).sort_values(f"flow_{a.key}_mean", ascending=False).to_csv(out / f"stats_{a.exp}.csv",
                                                                                index=False)
    print(f"best={best}; wrote {out / f'stats_{a.exp}.json'}")
    for m in sorted(summary, key=lambda m: -summary[m]["flow"][a.key]["mean"]):
        f, h = summary[m]["flow"][a.key], summary[m]["hash"][a.key]
        print(f"  {m:12s} flow {f['mean']:.4f}±{f['sd']:.4f}  hash {h['mean']:.4f}±{h['sd']:.4f}  "
              f"holm_p={comp.get(m, {}).get('holm_p', '-')}")


if __name__ == "__main__":
    main()
