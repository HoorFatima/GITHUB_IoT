"""
Validity experiments E-A, E-C, E-D (plan 2026-12-12), run one after another once the CAOS v3 chain
(src/v3/run_after_queue.py) has exited, so the GPU is never shared. Each script skips finished seeds, so
re-running is safe.   python src/v3/queue_extra.py [--wait-pid N]     log: results/v3/logs/queue_extra.log
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / "venv312" / "Scripts" / "python.exe")
SEEDS = ",".join(str(s) for s in range(42, 52))
STEPS = [["src/v3/exp_campaign.py", "--seeds", SEEDS],
         ["src/v3/exp_hashlevel.py", "models", "--seeds", SEEDS],
         ["src/v3/exp_shap_removal.py", "--seeds", SEEDS]]


def alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-pid", type=int, help="start only after this process (the CAOS chain) has exited")
    a = ap.parse_args()
    os.chdir(ROOT)
    log = ROOT / "results" / "v3" / "logs" / "queue_extra.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as fh:
        while a.wait_pid and alive(a.wait_pid):
            time.sleep(600)
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        for s in STEPS:
            fh.write(f"\n=== {time.ctime()} {' '.join(s)}\n"); fh.flush()
            rc = subprocess.run([PY, "-u", *s], stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
            fh.write(f"=== exit {rc}\n"); fh.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
