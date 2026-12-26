"""
v3 job queue: same runner as src/rerun_queue.py (resumable, one-queue lock, outputs-parse = done),
new job list:
  (a) leakage-free datasets, seeds 42..51: fusion_smart, fusion_none, baseline (PCAP-only, no SMOTE)
  (b) headline: 15 models (14 v2 + caos) x 10 seeds on fusion_smart          -> train_<model>
  (c) sandbox / capture-campaign tests (XGBoost, 10 seeds)                   -> sandbox_xgboost_s<seed>
  (d) v2 experiment scripts on v3 data, 10 seeds (exp_cross_arch dropped: superseded by CAOS-IDS;
      HPO kept at seed 42 only, as in v2)
  (e) SHAP (seed 42) and the PCAP-only baseline, 15 models x 10 seeds
  (f) CPU-only timing benchmark, 15 models x 3 seeds, train capped at 20k rows/class

  python src/v3/queue_v3.py --list | --smoke | (no flag = full run) [--only <substring>]
"""
import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
import rerun_queue as rq  # noqa: E402
from rerun_queue import Job, EST_TRAIN_MIN, _build_check, _train_check  # noqa: E402

ROOT, PY = rq.ROOT, rq.PY
SEEDS = list(range(42, 52))
MODELS15 = rq.MODELS14 + ["caos"]
EXPERIMENTS = [e for e in rq.EXPERIMENTS if e[0] != "exp_cross_arch"]
EST = dict(EST_TRAIN_MIN, caos=40)
TIMING_CAP = 20_000   # train rows per class in the CPU timing benchmark


def build_jobs(smoke: bool) -> tuple:
    res = ROOT / ("results/v3_smoke" if smoke else "results/v3")
    data = ROOT / ("data/v3_smoke" if smoke else "data/v3")
    seeds = SEEDS[:1] if smoke else SEEDS
    models = ["dt", "mlp", "caos"] if smoke else MODELS15
    v3 = lambda n: str(SRC / "v3" / n)
    src = lambda n: str(SRC / n)
    ddir = lambda kind, s: data / (f"baseline_s{s}" if kind == "baseline" else f"fusion_{kind}_s{s}")
    tmpl = lambda kind, s: str(ddir(kind, s)).replace(f"_s{s}", "_s{seed}")
    jobs = []

    for s in seeds:                                                      # (a)
        for kind in ("smart", "none", "baseline"):
            d = ddir(kind, s)
            cmd = [PY, v3("preprocess_v3.py"), "--seed", str(s), "--out-dir", str(d),
                   "--modality", "pcap" if kind == "baseline" else "fusion",
                   "--smote", "none" if kind == "baseline" else kind]
            outs = [d / f for f in ("X_train.npy", "X_val.npy", "X_test.npy", "y_train.npy", "y_val.npy",
                                    "y_test.npy", "metadata.json", "split_meta.json", "hash_test.npy",
                                    "leakage_audit.json")]
            jobs.append(Job(f"build_{d.name}", cmd, outs, 2, check=_build_check(d, s)))

    def train_jobs(exp, prefix):
        out = []
        for m in models:
            cmd = [PY, v3("train_v3.py"), "--experiment", exp, "--models", m, "--n_runs", str(len(seeds)),
                   "--data-dir-template", str(data / (exp + "_s{seed}")), "--results-root", str(res),
                   "--no-save-model"] + (["--train-cap-per-class", str(rq.SMOKE_CAP)] if smoke else [])
            outs = [res / "metrics" / f"{exp}_{m}_agg.json", res / "metrics" / f"{exp}_{m}.csv"]
            for i, s in enumerate(seeds):
                outs += [res / "checkpoints" / exp / m / f"seed_{s}_run{i}.json",
                         res / "checkpoints" / exp / m / f"preds_seed_{s}.npz"]
            est = 2 * EST[m] if exp == "fusion_smart" else max(1, EST[m] // 4)   # v2 estimates were 5 seeds
            out.append(Job(f"{prefix}{m}", cmd, outs, 1 if smoke else est,
                           deps=[f"build_{exp}_s{s}" for s in seeds], check=_train_check(outs[0], len(seeds))))
        return out

    jobs += train_jobs("fusion_smart", "train_")                         # (b)

    for s in ([] if smoke else seeds):                                   # (c) no smoke mode: ~15 min/seed
        o = res / "metrics" / f"sandbox_xgboost_s{s}.json"
        jobs.append(Job(f"sandbox_xgboost_s{s}", [PY, v3("exp_sandbox.py"), "--seeds", str(s),
                                                  "--results-root", str(res)], [o], 1 if smoke else 15))

    for s in seeds:                                                      # (d)
        for script, out, kinds_, est, sseeds in EXPERIMENTS:
            if script == "exp_optuna_hpo" and s != 42:
                continue
            o = res / "metrics" / f"{out}_s{s}.json"
            cmd = [PY, src(script + ".py"), "--seed", str(s), "--results-root", str(res),
                   "--data-dir", tmpl(kinds_[0], s)]
            if script == "exp_controlled_ablation":
                cmd += ["--baseline-dir", tmpl("baseline", s)]
            if script == "exp_5seed_sweep":
                cmd += ["--none-dir", tmpl("none", s), "--smart-dir", tmpl("smart", s)]
            if smoke:
                cmd.append("--smoke")
            jobs.append(Job(f"{out if out.startswith('exp') else 'exp_' + out}_s{s}", cmd, [o],
                            1 if smoke else est, deps=[f"build_{ddir(k, s).name}" for k in kinds_]))

    o = res / "metrics" / "shap_xgboost_s42.json"                        # (e)
    jobs.append(Job("shap_xgboost_s42", [PY, src("shap_xgb.py"), "--seed", "42", "--results-root", str(res),
                                         "--data-dir", tmpl("smart", 42)] + (["--smoke"] if smoke else []),
                    [o, o.with_suffix(".npz")], 1 if smoke else 10, deps=["build_fusion_smart_s42"]))
    jobs += train_jobs("baseline", "train_baseline_")

    # (f) CPU-only timing benchmark: all 15 models on one device, train capped at TIMING_CAP rows/class,
    #     3 seeds (timing varies little across seeds; accuracy comes from (b), not from here)
    tres = ROOT / ("results/v3_smoke_cpu_timing" if smoke else "results/v3_cpu_timing")
    for m in models:
        cmd = [PY, v3("train_v3.py"), "--force-cpu", "--experiment", "fusion_smart", "--models", m,
               "--n_runs", "1" if smoke else "3", "--data-dir-template", str(data / "fusion_smart_s{seed}"),
               "--results-root", str(tres), "--no-save-model",
               "--train-cap-per-class", str(rq.SMOKE_CAP if smoke else TIMING_CAP)]
        jobs.append(Job(f"timing_cpu_{m}", cmd, [tres / "metrics" / f"fusion_smart_{m}_agg.json"],
                        1 if smoke else max(2, EST[m] // 3), deps=["build_fusion_smart_s42"],
                        check=_train_check(tres / "metrics" / f"fusion_smart_{m}_agg.json", 1 if smoke else 3)))
    return jobs, res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    rq.build_jobs = build_jobs
    rq.run_queue(a.smoke, a.only, a.list)
