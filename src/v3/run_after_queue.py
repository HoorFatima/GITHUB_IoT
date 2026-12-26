"""
Wait until the v3 queue worker (pid in results/v3/queue/queue.lock) has exited, then run the CAOS-IDS v3
experiments one after another (never in parallel with the queue). Re-running is safe: caos_v3 resumes from
its checkpoints.   python src/v3/run_after_queue.py      log: results/caos_v3/run_after_queue.log
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "results" / "v3" / "queue" / "queue.lock"
PY = str(ROOT / "venv312" / "Scripts" / "python.exe")
STEPS = [["--all"]] + [["--baselines", e] for e in ("E3_unseen_x86", "E4_unseen_mips", "E5a_lofo", "E5b_unseen_arch_family")]


def alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def main():
    os.chdir(ROOT)
    log = ROOT / "results" / "caos_v3" / "run_after_queue.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as fh:
        while not os.environ.get("NO_WAIT") and LOCK.exists() and alive(int(LOCK.read_text().split()[0])):
            time.sleep(600)
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        for s in STEPS:
            fh.write(f"\n=== {time.ctime()} caos_v3 {' '.join(s)}\n"); fh.flush()
            rc = subprocess.run([PY, "-u", "src/v3/caos_v3.py", *s], stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
            fh.write(f"=== exit {rc}\n"); fh.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
