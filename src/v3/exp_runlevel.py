"""
Run-level modality comparison (review response): one row per run (= malware or benign sample, keyed by Hash).

  Features per run:  pcap = mean of its flows; sar = mean of its SAR rows (as exp_hashlevel.hash_table);
                     sys  = system-call mix from strace: share of each Call_* among all counts + log10 of the total count.
                            strace rows are windows of (mostly) 20 consecutive calls with a count per call name, so each call
                            is counted in up to 20 windows: shares approximate call frequencies, the total is about 20x the calls.
  Only runs with all three modalities are kept, so every group is tested on the same runs per seed.
  Groups: sys, sar, pcap, sar+pcap, all. Same hash split, cleaner and scaler as exp_hashlevel.run_models
  (no SMOTE, no feature selection). Models: xgboost, rf, lgbm, mlp. MIPSEL, 7 classes.

  --task all      7-class task (benign runs all come from a later capture period)
  --task sameday  malware runs captured 2025-06-29 only, no Benign: family classification the campaign cannot explain
  --task campaign train on the malware of one campaign + Benign, score the malware of another (exp_campaign.SCENARIOS).
                  Unknown runs have no strace rows, so all withheld runs have a family name here.
  --task probe    within malware, predict the capture campaign from each group (exp_hashlevel.run_probe;
                  MIPSEL Mirai Jun vs Sep 2025, ARM Mirai and Unknown Apr vs Jun 2025). AUROC near 1 = group encodes campaign.

  --runs executed  only runs with at least MIN_CALLS system calls (most ARM benign runs stop after 16 calls)
  --runs unique    one run per identical system-call profile, so that no profile is in both training and test data

  python src/v3/exp_runlevel.py --task all --seeds 42,43,44,45,46,47,48,49,50,51
Output: results/v3/metrics/runlevel_[sameday_|campaign_][executed_|unique_][<scenario>_]<group>_s<seed>.json, runlevel_probe.json;
        cache data/v3/strace_<arch>_byhash.parquet
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_hashlevel as hl  # noqa: E402
from exp_campaign import BENIGN_MONTH, SCENARIOS, load_arch  # noqa: E402
from exp_sandbox import ROOT  # noqa: E402
from utils import load_config, set_seed  # noqa: E402

STRACE = {"mipsel": ROOT.parent / "Dataset" / "mipsel" / "mipsel" / "Parquet_Format" / "strace.parquet",
          "arm": ROOT.parent / "Dataset" / "arm" / "Parquet Format" / "strace.parquet"}
MODELS = ("xgboost", "rf", "lgbm", "mlp")
MIN_CALLS = 100
GROUPS = {"sys": lambda c: c.startswith("sys_"),
          "sar": lambda c: c.startswith("sar_"),
          "pcap": lambda c: not c.startswith(("sar_", "sys_")),
          "sar+pcap": lambda c: not c.startswith("sys_"),
          "all": lambda c: True}


def strace_by_hash(path) -> pd.DataFrame:
    """Sum the one-hot Call_* columns per Hash, one row group at a time (the whole file does not fit in RAM)."""
    f = pq.ParquetFile(path)
    calls = [c for c in f.schema_arrow.names if c.startswith("Call_")]
    parts = []
    for i in range(f.metadata.num_row_groups):
        d = f.read_row_group(i, columns=["Hash"] + calls).to_pandas()
        parts.append(d[calls].fillna(0).astype(np.float64).groupby(d["Hash"]).sum())
    cnt = pd.concat(parts).groupby(level=0).sum()
    total = cnt.sum(axis=1)
    out = cnt.div(total.where(total > 0, 1), axis=0)
    out.columns = ["sys_" + c[5:] for c in calls]
    out["sys_log10_total_calls"] = np.log10(total + 1)
    return out


def n_calls(t) -> pd.Series:
    """System calls of a run. Window i of a run holds min(i, 20) calls, so the summed counts give the exact number."""
    total = 10 ** t["sys_log10_total_calls"] - 1
    return pd.Series(np.where(total <= 210, (np.sqrt(8 * total + 1) - 1) / 2, 20 + (total - 210) / 20), t.index).round()


def select_runs(t, which) -> pd.DataFrame:
    if which == "executed":
        return t[n_calls(t) >= MIN_CALLS]
    if which == "unique":
        return t[~t[[c for c in t.columns if c.startswith("sys_")]].round(9).duplicated()]
    return t


def self_check():
    """Tiny two-group parquet: proportions sum to 1 per hash and totals are counted across row groups."""
    import tempfile
    import pyarrow as pa
    d = pd.DataFrame({"Hash": ["a", "a", "b", "a"], "Call_read": [1, 0, 1, 1], "Call_open": [0, 1, 0, 0]})
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "t.parquet"
        pq.write_table(pa.Table.from_pandas(d), p, row_group_size=2)
        s = strace_by_hash(p)
    assert np.allclose(s.loc["a", ["sys_read", "sys_open"]], [2 / 3, 1 / 3]), s
    w = pd.DataFrame({"sys_log10_total_calls": np.log10(np.array([10, 136, 210, 230, 1810]) + 1)}, index=list("abcde"))
    assert n_calls(w).tolist() == [4, 16, 20, 21, 100] and list(select_runs(w, "executed").index) == ["e"]
    assert len(select_runs(pd.concat([w, w]), "unique")) == 5
    assert np.isclose(s.loc["a", "sys_log10_total_calls"], np.log10(4)) and s.loc["b", "sys_read"] == 1.0, s


def run_table(cfg, arch) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs with PCAP, SAR and strace: hash_table joined with the cached per-run syscall mix; also returns hmeta."""
    cache = ROOT / "data" / "v3" / f"strace_{arch}_byhash.parquet"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        strace_by_hash(STRACE[arch]).to_parquet(cache)
    pcap, sar, hmeta = load_arch(cfg, arch)
    return hl.hash_table(pcap, sar, hmeta).join(pd.read_parquet(cache), how="inner"), hmeta


def run_groups(cfg, seeds, groups, t, out_dir, pre, task, held=None):
    for seed in seeds:
        for g in groups.split(","):
            dst = out_dir / f"{pre}{g.replace('+', '_')}_s{seed}.json"
            if dst.exists():
                print(f"skip {dst}"); continue
            cols = [c for c in t.columns if c.startswith("_") or GROUPS[g](c)]
            set_seed(seed)
            print(f"[runlevel {task} s{seed}] group={g} d={len(cols) - 2}", flush=True)
            r = hl.run_models(cfg, seed, t[cols], held=None if held is None else held[cols])
            r["group"], r["task"] = g, task
            dst.write_text(json.dumps(r, indent=2, default=float), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["all", "sameday", "campaign", "probe"], default="all")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--runs", choices=["all", "executed", "unique"], default="all")
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--results-root", default=str(ROOT / "results" / "v3"))
    a = ap.parse_args()
    self_check()
    cfg = load_config(str(ROOT / "config.yaml"))
    seeds = [int(s) for s in a.seeds.split(",")]
    out_dir = Path(a.results_root) / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.task == "probe":
        hl.GROUPS = {g: GROUPS[g] for g in a.groups.split(",")}
        out, tabs = {}, {}
        for name, (arch, label, m0, m1) in hl.PROBES.items():
            if arch not in tabs:
                tabs = {arch: run_table(cfg, arch)[0]}
            s = tabs[arch]
            n = s.loc[s["_label"] == label, "_month"].value_counts()
            if min(n.get(m0, 0), n.get(m1, 0)) < 5:      # e.g. ARM Unknown runs have no strace rows
                print(f"skip probe {name}: runs {m0}={n.get(m0, 0)} {m1}={n.get(m1, 0)}", flush=True)
                out[name] = {"skipped": True, "n": {m0: int(n.get(m0, 0)), m1: int(n.get(m1, 0))}}
                continue
            out[name] = hl.run_probe(s, label, m0, m1, seeds)
        (out_dir / "runlevel_probe.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        return
    hl.HL_MODELS = MODELS
    tag = "" if a.runs == "all" else a.runs + "_"
    if a.task == "campaign":
        tabs = {arch: select_runs(run_table(cfg, arch)[0], a.runs) for arch in ("mipsel", "arm")}
        for sc, (arch, train_m, held_m) in SCENARIOS.items():
            t = tabs[arch]
            tr = t[t["_month"].isin(train_m + (BENIGN_MONTH,))]
            held = t[t["_month"].isin(held_m) & (t["_label"] != "Benign")]
            print(f"{sc}: train campaign {tr['_label'].value_counts().to_dict()}; "
                  f"withheld {held['_label'].value_counts().to_dict()}", flush=True)
            run_groups(cfg, seeds, a.groups, tr, out_dir, f"runlevel_campaign_{tag}{sc}_", "campaign", held)
        return
    t, hmeta = run_table(cfg, "mipsel")
    t = select_runs(t, a.runs)
    if a.task == "sameday":
        day = hmeta.set_index("Hash")["capture_start"].dt.strftime("%Y-%m-%d")
        t = t[(day.reindex(t.index) == "2025-06-29").to_numpy() & (t["_label"] != "Benign").to_numpy()]
    print(f"task {a.task}: runs with pcap+sar+strace: {len(t)}; labels: {t['_label'].value_counts().to_dict()}", flush=True)
    pre = ("runlevel_sameday_" if a.task == "sameday" else "runlevel_") + tag
    run_groups(cfg, seeds, a.groups, t, out_dir, pre, a.task)


if __name__ == "__main__":
    main()
