"""
Tail of the v3 chain, run ALONE once every other worker has exited, so the measurements are uncontended:
  1. CAOS E7 efficiency (latency / peak GPU memory)   2. caos_v3_post tables
  3. queue_v3.py with no filter = the 15 timing_cpu_* jobs (and anything else still pending)
  4. checkpoint index
    python src/v3/finish_chain.py --wait-pids 1 2 3      log: results/v3/logs/finish_chain.log
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / "venv312" / "Scripts" / "python.exe")
STEPS = [["src/v3/caos_v3.py", "--exp", "E7_efficiency"],
         ["src/v3/caos_v3_post.py"],
         ["src/v3/queue_v3.py"],
         ["src/v3/checkpoint_index.py"]]


def alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-pids", type=int, nargs="+", required=True)
    a = ap.parse_args()
    os.chdir(ROOT)
    log = ROOT / "results" / "v3" / "logs" / "finish_chain.log"
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"\n=== {time.ctime()} waiting for {a.wait_pids}\n"); fh.flush()
        while any(alive(p) for p in a.wait_pids):
            time.sleep(300)
        lock = ROOT / "results" / "v3" / "queue" / "queue.lock"
        lock.unlink(missing_ok=True)   # main queue has exited; a leftover lock would block step 3
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        for s in STEPS:
            fh.write(f"\n=== {time.ctime()} {' '.join(s)}\n"); fh.flush()
            rc = subprocess.run([PY, "-u", *s], stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
            fh.write(f"=== exit {rc}\n"); fh.flush()
        fh.write(f"\n=== {time.ctime()} ALL DONE\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
