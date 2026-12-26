"""Sequential, resumable job runner for the v2 re-run of the original benchmark.

One job at a time, each as a child process, log per job in <root>/queue/<job>.log, state in
<root>/queue/status.json. A job is DONE iff all its output files exist and parse (json loads,
npz opens, split_meta says disjoint+seed, agg json has the expected n_runs) - so killing the queue
(or rebooting) and starting it again just continues. Failures never stop the queue.

  python src/rerun_queue.py --list            # job table + status, runs nothing
  python src/rerun_queue.py --smoke           # 1 seed, 2 models, tiny train subsample -> results/v2_smoke
  python src/rerun_queue.py                   # the real thing (long)  [use rerun_v2.cmd to detach]
  python src/rerun_queue.py --only exp_       # only jobs whose name contains 'exp_'

Job groups (in this order):
  (a) build_<dataset>: fusion_{smart,full,none}_s{42..46}, baseline_s{42..46}
  (b) train_<model>: the 14-model queue of run_fusion.sh x 5 seeds on fusion_smart (headline)
  (c) exp_<name>_s<seed>: 14 experiment scripts, seed-major; all 5 seeds except exp_optuna_hpo (seed 42 only,
      50+50 Optuna trials is est. >2 h per seed)
  (d) shap_xgboost_s42
"""
import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
SEEDS = [42, 43, 44, 45, 46]
MODELS14 = ["rf", "extratrees", "dt", "xgboost", "lgbm", "adaboost", "lr", "svm", "nb",
            "mlp", "cnn1d", "bilstm", "cnn_lstm", "autoencoder"]
SMOKE_MODELS = ["dt", "mlp"]
SMOKE_CAP = 400  # train rows per class in --smoke

# script, output basename (results/<root>/metrics/<out>_s<seed>.json), dataset kinds, est minutes (GUESS, not measured), seeds
EXPERIMENTS = [
    ("exp_controlled_ablation",   "controlled_ablation",   ["none", "baseline"], 45, SEEDS),
    ("exp_hefs_ablation",         "hefs_ablation",         ["none"],  10, SEEDS),
    ("exp_hefs_ablation_smote",   "hefs_ablation_smote",   ["smart"], 20, SEEDS),
    ("exp_hefs_lambda_sweep",     "hefs_lambda_sweep",     ["smart"], 25, SEEDS),
    ("exp2b_modality_hefs",       "exp2b_modality_hefs",   ["smart"], 20, SEEDS),
    ("exp2b_nosmote",             "exp2b_nosmote",         ["none"],  10, SEEDS),
    ("exp3_no_smote",             "exp3_no_smote",         ["none"],  10, SEEDS),
    ("exp4_no_hefs",              "exp4_no_hefs",          ["smart"], 10, SEEDS),
    ("exp56_scaler_ablation",     "exp56_scaler_ablation", ["smart"], 25, SEEDS),
    ("exp_cross_arch",            "cross_arch",            ["none"],  10, SEEDS),
    ("exp_learning_curves",       "learning_curves",       ["none"],  10, SEEDS),
    ("exp_optuna_hpo",            "hpo_results",           ["none"], 150, [42]),
    ("exp_5seed_sweep",           "exp_5seed_sweep",       ["none", "smart"], 25, SEEDS),
    ("exp_tiered_smote",          "exp_tiered_smote",      ["none"],  15, SEEDS),
]
EST_BUILD_MIN = {"smart": 2, "full": 4, "none": 2, "baseline": 2}
EST_TRAIN_MIN = {"rf": 20, "extratrees": 8, "dt": 5, "xgboost": 8, "lgbm": 10, "adaboost": 40, "lr": 25,
                 "svm": 90, "nb": 4, "mlp": 40, "cnn1d": 50, "bilstm": 65, "cnn_lstm": 45, "autoencoder": 30}  # 5 seeds, guess


@dataclass
class Job:
    name: str
    cmd: list
    outputs: list                      # Paths that must exist+parse
    est_min: float = 1.0
    deps: list = field(default_factory=list)   # job names whose outputs this job reads
    check: object = None               # optional extra validator(job) -> None or raises


# ──────────────────────────────────────────────────────────────
# "done" checks
# ──────────────────────────────────────────────────────────

def _parses(p: Path):
    if not p.exists():
        raise FileNotFoundError(p)
    if p.suffix == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    if p.suffix == ".npz":
        import numpy as np
        with np.load(p, allow_pickle=False) as z:
            z.files  # opens the zip directory
            for k in z.files:
                z[k]  # forces CRC/decompress of every member
    elif p.suffix == ".npy":
        import numpy as np
        np.load(p, mmap_mode="r")
    elif p.stat().st_size == 0:
        raise ValueError(f"empty {p}")
    return None


def is_done(job: Job) -> tuple:
    try:
        for p in job.outputs:
            _parses(p)
        if job.check:
            job.check()
        return True, ""
    except Exception as e:  # missing, truncated, wrong content
        return False, f"{type(e).__name__}: {e}"


def _build_check(d: Path, seed: int):
    def chk():
        m = json.loads((d / "split_meta.json").read_text(encoding="utf-8"))
        assert m["seed"] == seed and m["disjoint_asserted"] is True, "split_meta mismatch"
        assert m["rows"]["test"] > 0 and m["hashes"]["test"] > 0, "empty test split"
    return chk


def _train_check(agg: Path, n_seeds: int):
    def chk():
        a = json.loads(agg.read_text(encoding="utf-8"))
        assert a.get("n_runs") == n_seeds and "f1_eval_mean" in a, f"agg incomplete: n_runs={a.get('n_runs')}"
    return chk


# ──────────────────────────────────────────────────────────────
# job list
# ──────────────────────────────────────────────────────────────

def build_jobs(smoke: bool) -> tuple:
    res = ROOT / ("results/v2_smoke" if smoke else "results/v2")
    data = ROOT / ("data/processed_smoke" if smoke else "data/processed")
    seeds = SEEDS[:1] if smoke else SEEDS
    jobs = []
    src = lambda n: str(ROOT / "src" / n)
    ddir = lambda kind, s: data / (f"baseline_s{s}" if kind == "baseline" else f"fusion_{kind}_s{s}")

    # (a) datasets
    kinds = ["smart", "none", "baseline"] if smoke else ["smart", "none", "baseline"]  # fusion_full: built for reference before, read by no experiment
    for s in seeds:
        for kind in kinds:
            d = ddir(kind, s)
            if kind == "baseline":   # PCAP-only, no SMOTE (controlled ablation A1 is defined as no-SMOTE)
                cmd = [PY, src("preprocessing.py"), "--arch", "mipsel", "--modality", "pcap", "--seed", str(s),
                       "--smote", "none", "--out-dir", str(d)]
            else:
                cmd = [PY, src("preprocess_fusion.py"), "--seed", str(s), "--smote", kind, "--out-dir", str(d)]
            outs = [d / f for f in ("X_train.npy", "X_val.npy", "X_test.npy", "y_train.npy", "y_val.npy",
                                    "y_test.npy", "metadata.json", "split_meta.json")]
            jobs.append(Job(f"build_{d.name}", cmd, outs, EST_BUILD_MIN[kind], check=_build_check(d, s)))

    # (b) training, 14 models x seeds: fusion_smart (headline) and baseline (PCAP-only, Table "Experiment 1").
    # baseline jobs are appended after the experiments below; fusion jobs keep their original names.
    def train_jobs(exp, prefix):
        out = []
        for m in (SMOKE_MODELS if smoke else MODELS14):
            cmd = [PY, src("train.py"), "--experiment", exp, "--models", m, "--n_runs", str(len(seeds)),
                   "--data-dir-template", str(data / (exp + "_s{seed}")), "--results-root", str(res),
                   "--no-save-model"]
            if smoke:
                cmd += ["--train-cap-per-class", str(SMOKE_CAP)]
            outs = [res / "metrics" / f"{exp}_{m}_agg.json", res / "metrics" / f"{exp}_{m}.csv"]
            for i, s in enumerate(seeds):
                outs += [res / "checkpoints" / exp / m / f"seed_{s}_run{i}.json",
                         res / "checkpoints" / exp / m / f"preds_seed_{s}.npz"]
            # baseline is ~9x smaller than fusion (no SMOTE, 28 features): scale the estimate
            est = EST_TRAIN_MIN[m] if exp == "fusion_smart" else max(1, EST_TRAIN_MIN[m] // 8)
            out.append(Job(f"{prefix}{m}", cmd, outs, est if not smoke else 1,
                           deps=[f"build_{exp}_s{s}" for s in seeds],
                           check=_train_check(outs[0], len(seeds))))
        return out
    jobs += train_jobs("fusion_smart", "train_")

    # (c) experiment scripts, seed-major
    for s in seeds:
        for script, out, kinds_, est, sseeds in EXPERIMENTS:
            if s not in sseeds:
                continue
            o = res / "metrics" / f"{out}_s{s}.json"
            cmd = [PY, src(script + ".py"), "--seed", str(s), "--results-root", str(res),
                   "--data-dir", str(ddir(kinds_[0], s)).replace(f"_s{s}", "_s{seed}")]
            if script == "exp_controlled_ablation":
                cmd += ["--baseline-dir", str(ddir("baseline", s)).replace(f"_s{s}", "_s{seed}")]
            if script == "exp_5seed_sweep":
                cmd += ["--none-dir", str(ddir("none", s)).replace(f"_s{s}", "_s{seed}"),
                        "--smart-dir", str(ddir("smart", s)).replace(f"_s{s}", "_s{seed}")]
            if smoke:
                cmd.append("--smoke")
            jobs.append(Job(f"{out if out.startswith('exp') else 'exp_' + out}_s{s}", cmd, [o], 1 if smoke else est,
                            deps=[f"build_{ddir(k, s).name}" for k in kinds_]))

    # (d) SHAP, headline config, seed 42
    o = res / "metrics" / "shap_xgboost_s42.json"
    cmd = [PY, src("shap_xgb.py"), "--seed", "42", "--results-root", str(res),
           "--data-dir", str(ddir("smart", 42)).replace("_s42", "_s{seed}")]
    if smoke:
        cmd.append("--smoke")
    jobs.append(Job("shap_xgboost_s42", cmd, [o, o.with_suffix(".npz")], 1 if smoke else 10,
                    deps=["build_fusion_smart_s42"]))

    # (e) PCAP-only baseline, 14 models x seeds (paper Table "Experiment 1"); added after launch, runs last
    jobs += train_jobs("baseline", "train_baseline_")
    return jobs, res


# ──────────────────────────────────────────────────────────────
# runner
# ──────────────────────────────────────────────────────────────

def _write_json_atomic(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    for attempt in range(20):  # Windows: replace fails while a reader (watch_v2.py) has the file open
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.5)
    os.replace(tmp, path)


def _pid_alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def acquire_lock(qdir: Path):
    lock = qdir / "queue.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text().strip())
        except ValueError:
            pid = -1
        if pid > 0 and _pid_alive(pid):
            sys.exit(f"another queue is running (pid {pid}); not starting a second one")
        lock.unlink()  # stale lock from a killed/rebooted run
    lock.write_text(str(os.getpid()))
    return lock


def run_queue(smoke: bool, only: str = None, list_only: bool = False):
    jobs, res = build_jobs(smoke)
    qdir = res / "queue"
    qdir.mkdir(parents=True, exist_ok=True)
    status_path = qdir / "status.json"
    old = json.loads(status_path.read_text()).get("jobs", {}) if status_path.exists() else {}
    state = {j.name: {"status": "pending", "elapsed_s": old.get(j.name, {}).get("elapsed_s"),
                      "est_min": j.est_min} for j in jobs}
    sel = [j for j in jobs if not only or only in j.name]

    for j in sel:
        ok, why = is_done(j)
        state[j.name]["status"] = "done" if ok else "pending"

    def flush(extra=None):
        counts = {k: sum(1 for v in state.values() if v["status"] == k) for k in ("done", "failed", "pending", "running")}
        _write_json_atomic(status_path, {"updated": datetime.now().isoformat(timespec="seconds"), "smoke": smoke,
                                         "counts": counts, "jobs": state, **(extra or {})})

    if list_only:
        print(f"{'job':44} {'status':8} {'est_min':>7}   (estimates are guesses, not measurements)")
        for j in sel:
            print(f"{j.name:44} {state[j.name]['status']:8} {j.est_min:7.0f}")
        todo = sum(j.est_min for j in sel if state[j.name]["status"] != "done")
        print(f"\n{len(sel)} jobs, {sum(state[j.name]['status']=='done' for j in sel)} done; "
              f"remaining est. {todo/60:.1f} h; root={res}")
        return

    lock = acquire_lock(qdir)
    flush()
    try:
        for j in sel:
            st = state[j.name]
            if st["status"] == "done":
                continue
            missing = [d for d in j.deps if d in state and not is_done(next(x for x in jobs if x.name == d))[0]]
            if missing:
                st.update(status="failed", error=f"dependency not done: {missing[:3]}")
                print(f"[{j.name}] SKIP (deps not done: {missing[:3]})", flush=True)
                flush()
                continue
            st.update(status="running", started=datetime.now().isoformat(timespec="seconds"), error=None)
            flush()
            log = qdir / f"{j.name}.log"
            t0 = time.time()
            print(f"[{j.name}] start", flush=True)
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"\n===== {datetime.now().isoformat(timespec='seconds')} {' '.join(map(str, j.cmd))}\n")
                f.flush()
                rc = subprocess.call(j.cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
            ok, why = is_done(j)
            # done iff outputs exist+parse (the spec); a nonzero exit AFTER valid outputs (seen: native crash at
            # interpreter shutdown in exp_cross_arch, rc 0xC0000409) is recorded as a warning, not a failure.
            st.update(status="done" if ok else "failed", elapsed_s=round(time.time() - t0, 1),
                      returncode=rc, finished=datetime.now().isoformat(timespec="seconds"),
                      error=None if ok else (why if rc == 0 else f"exit code {rc}; {why}"),
                      warning=f"exit code {rc} but outputs valid" if (ok and rc != 0) else None)
            print(f"[{j.name}] {st['status']} in {st['elapsed_s']}s" + (f" ({st['error']})" if st["error"] else "") + (f" [warning: {st['warning']}]" if st.get("warning") else ""), flush=True)
            flush()
    finally:
        lock.unlink(missing_ok=True)
        flush()
    c = {k: sum(1 for v in state.values() if v["status"] == k) for k in ("done", "failed", "pending")}
    print(f"queue finished: {c}", flush=True)
    return c


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="1 seed, 2 models, tiny subsample, results/v2_smoke")
    ap.add_argument("--list", action="store_true", help="print jobs + status and exit")
    ap.add_argument("--only", default=None, help="run only jobs whose name contains this substring")
    a = ap.parse_args()
    run_queue(a.smoke, a.only, a.list)
