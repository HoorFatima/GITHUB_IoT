"""Live terminal view of the v2 re-run queue: progress header + the running job's log, streamed as written.
Read-only: closing this window does not affect the queue.  Usage: python src/watch_v2.py"""
import json, os, re, sys, time
from pathlib import Path

Q = Path(__file__).resolve().parents[1] / "results" / "v2" / "queue"
RUNNER = Q / "runner.log"


def current_job():
    """Last job that started in runner.log and has not finished yet."""
    if not RUNNER.exists():
        return None
    job = None
    for line in RUNNER.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\[(\S+)\] (start|done|failed|FAILED)", line)
        if m:
            job = m.group(1) if m.group(2) == "start" else (None if m.group(1) == job else job)
    return job


def header():
    try:
        jobs = json.loads((Q / "status.json").read_text(encoding="utf-8"))
        jobs = jobs.get("jobs", jobs)
        states = [v.get("state", v.get("status")) if isinstance(v, dict) else v for v in jobs.values()]
        done, failed = states.count("done"), states.count("failed")
        return f"=== v2 queue: {done}/{len(states)} done, {failed} failed  [{time.strftime('%H:%M:%S')}] ==="
    except Exception:
        return f"=== v2 queue: status unavailable [{time.strftime('%H:%M:%S')}] ==="


def main():
    os.system("")  # enable ANSI on Windows consoles
    shown_job, fh, last_hdr = None, None, 0.0
    while True:
        job = current_job()
        if job != shown_job:
            print(f"\n\033[1;36m{header()}\033[0m\n\033[1;33m>>> now running: {job or '(idle / between jobs)'}\033[0m", flush=True)
            if fh:
                fh.close()
            fh, shown_job = None, job
            if job and (Q / f"{job}.log").exists():
                fh = open(Q / f"{job}.log", encoding="utf-8", errors="replace")  # from start: show the whole job
        if fh:
            for line in fh.readlines():
                sys.stdout.write(line)
            sys.stdout.flush()
        elif job and (Q / f"{job}.log").exists():
            shown_job = None  # log appeared after the job started; reopen next tick
        if time.time() - last_hdr > 300:  # progress line every 5 min
            print(f"\033[36m{header()}\033[0m", flush=True)
            last_hdr = time.time()
        time.sleep(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
