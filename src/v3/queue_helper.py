"""
Second worker for the v3 queue: runs the per-seed experiment jobs (exp_*) from the END of the list backwards while
queue_v3.py works forwards, so the two meet in the middle. A job counts as done the same way the queue counts it
(outputs exist and parse), so the main queue skips whatever this worker finished. Train, sandbox, SHAP, baseline and
CPU-timing jobs are left to the main queue (timing must run alone).

    python -u src/v3/queue_helper.py        log: results/v3/logs/queue_helper.log
Stops when the next job is within MARGIN positions of the job the main queue is running.
shortcut: no claim protocol with the main queue; at the meeting point one job may run twice (same seed, same output).
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import queue_v3  # noqa: E402
from rerun_queue import is_done  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / "results" / "v3" / "queue" / "status.json"
LOG = ROOT / "results" / "v3" / "logs" / "queue_helper.log"
MARGIN = 4


def main_running_index(names):
    try:
        jobs = json.loads(STATUS.read_text(encoding="utf-8"))["jobs"]
    except Exception:
        return None
    run = [n for n, v in jobs.items() if v.get("status") == "running"]
    return names.index(run[0]) if run and run[0] in names else None


def main():
    jobs = queue_v3.build_jobs(False)[0]
    names = [j.name for j in jobs]
    mine = [i for i, j in enumerate(jobs) if j.name.startswith("exp")]
    with open(LOG, "a", encoding="utf-8") as fh:
        def say(msg):
            fh.write(f"{datetime.now().isoformat(timespec='seconds')} {msg}\n"); fh.flush()
        say(f"helper start: {len(mine)} exp jobs, working backwards")
        for i in reversed(mine):
            j = jobs[i]
            if is_done(j)[0]:
                continue
            r = main_running_index(names)
            if r is not None and i <= r + MARGIN:
                say(f"stop: next job {j.name} (#{i}) is within {MARGIN} of main queue's #{r}")
                break
            say(f"[{j.name}] start")
            t0 = time.time()
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            with open(STATUS.parent / f"{j.name}.log", "a", encoding="utf-8") as jl:
                jl.write(f"\n===== {datetime.now().isoformat(timespec='seconds')} [helper] {' '.join(map(str, j.cmd))}\n"); jl.flush()
                p = subprocess.run(j.cmd, cwd=ROOT, stdout=jl, stderr=subprocess.STDOUT, env=env)
            ok = is_done(j)[0]
            say(f"[{j.name}] {'done' if ok else 'FAILED rc=%s' % p.returncode} in {time.time() - t0:.0f}s")
        say("helper exit")


if __name__ == "__main__":
    main()
