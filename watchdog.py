"""
watchdog.py  --  keep the experiment queue alive and the GPU busy
=================================================================
Every minute:
  * if no run_ctkd.py supervisor is alive and jobs are still pending, start one
    (detached, appending to runs/queue_0921.log). run_ctkd.py adopts a run that
    is already training instead of launching a duplicate, so this is safe even
    when only the supervisor died.
  * if a supervisor is alive but no training / eval process exists for 15
    minutes, it is hung: kill it so the next pass restarts it.
  * if the GPU sits under 5 % for 20 minutes while a job is running, say so.
It does not fix a job that keeps failing -- run_ctkd.py retries twice and moves
on, and the failure is written to the log for a person to read. To stop
relaunch loops it starts at most 3 supervisors an hour.

Events go to runs/watchdog.log, one line each. Nothing is printed while healthy.
"""

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# Under pythonw there is no console, so every console child (powershell,
# nvidia-smi, taskkill, python) would pop up its own window for a moment.
# Default every subprocess to CREATE_NO_WINDOW unless flags are given.
if os.name == "nt":
    _popen_init = subprocess.Popen.__init__

    def _no_window_init(self, *a, **kw):
        kw.setdefault("creationflags", subprocess.CREATE_NO_WINDOW)
        _popen_init(self, *a, **kw)

    subprocess.Popen.__init__ = _no_window_init

ROOT = Path(__file__).parent
PY = sys.executable
LOG = ROOT / "runs" / "watchdog.log"
QUEUE_LOG = ROOT / "runs" / "queue_0921.log"
DETACHED = 0x00000008 | subprocess.CREATE_NEW_PROCESS_GROUP
POLL = 60


def say(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def python_procs():
    ps = ("Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%.exe'\" | "
          "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                         capture_output=True, text=True).stdout
    procs = []
    for line in out.splitlines():
        pid, _, cmd = line.partition("\t")
        if pid.strip().isdigit():
            procs.append((int(pid), cmd))
    return procs


def gpu_util():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def gpu_peak(seconds=45, step=2):
    """Highest utilisation seen over a short window; None if unreadable."""
    peak, end = None, time.time() + seconds
    while time.time() < end:
        g = gpu_util()
        if g is not None:
            peak = g if peak is None else max(peak, g)
        time.sleep(step)
    return peak


def pending():
    try:
        out = subprocess.run([PY, "run_ctkd.py", "--pending"], cwd=ROOT,
                             capture_output=True, text=True, timeout=120).stdout
        return int(out.strip().splitlines()[-1])
    except Exception as e:
        say(f"WARN could not count pending jobs: {type(e).__name__}: {e}")
        return None


def launch_supervisor():
    fh = open(QUEUE_LOG, "a", encoding="utf-8")
    subprocess.Popen([PY, "-u", "run_ctkd.py"], cwd=ROOT, stdout=fh,
                     stderr=subprocess.STDOUT, creationflags=DETACHED)


EVENT = re.compile(r"FAILED|giving up|skipping|Traceback|Error|STALLED|"
                   r"done in|finished ->|attempt \d|MISMATCH|"
                   r"no finished teacher|already running")


def relay_queue_events(state):
    """Copy job starts / finishes / failures from the queue log into this log,
    so one file carries every event a person needs to react to."""
    try:
        size = QUEUE_LOG.stat().st_size
    except OSError:
        return
    if state["pos"] is None or size < state["pos"]:   # first pass, or log reset
        state["pos"] = size
        return
    if size == state["pos"]:
        return
    with open(QUEUE_LOG, "r", encoding="utf-8", errors="replace") as f:
        f.seek(state["pos"])
        chunk = f.read()
        state["pos"] = f.tell()
    for line in chunk.splitlines():
        if EVENT.search(line):
            say("QUEUE " + line.strip())


def job_dirs(ps):
    """save_dir of every job currently training / evaluating."""
    out = {}
    for pid, cmd in ps:
        if "train_progressive.py" in cmd or "eval_tta.py" in cmd:
            m = re.search(r"--save_dir\s+(\"[^\"]+\"|\S+)", cmd)
            if m:
                out[m.group(1).strip('"')] = pid
    return out


def report_job_change(prev, cur):
    """Announce job starts and ends from the process list itself. Reading the
    queue log was unreliable: two supervisors sharing one file rewrote it under
    each other, so the watchdog reports what it can see directly."""
    for d in cur.keys() - prev.keys():
        say(f"QUEUE START {Path(d).relative_to(ROOT) if Path(d).is_relative_to(ROOT) else d}")
    for d in prev.keys() - cur.keys():
        rels = sorted(Path(d).glob("*/results.json"), key=lambda p: p.stat().st_mtime)
        name = Path(d).relative_to(ROOT) if Path(d).is_relative_to(ROOT) else d
        best = None
        for rj in reversed(rels):
            try:
                rs = json.loads(rj.read_text())["results"]
                if rs:
                    best = rs[0]
                    break
            except Exception:
                continue
        if best:
            say(f"QUEUE END {name}  top-1={best['best_val_acc']}  "
                f"best epoch={best.get('best_epoch')}")
        else:
            say(f"ALERT job ended WITHOUT a result: {name}  (crash, kill or "
                f"stall) -- the supervisor will retry it once; read "
                f"{name}/stdout_try*.txt")


LOCK = ROOT / "runs" / "watchdog.lock"


def lock_holder():
    try:
        return int(LOCK.read_text().strip())
    except (OSError, ValueError):
        return None


def main():
    # Two watchdogs can be alive at once: the background scheduled task
    # (session 0, survives sign-out -- on 11 Oct a sign-out killed every run
    # for 23 h) and the Startup-folder copy started at logon. Only the one
    # named in runs/watchdog.lock acts; the other stands by and takes over
    # when that process is gone.
    say(f"watchdog started (pid {os.getpid()})")
    standby = False
    launches = []            # times of recent relaunches
    no_work_since = None
    last_gpu_active = time.time()
    told_empty = 0.0
    prev_jobs = None
    while True:
        try:
            # The process query (PowerShell / WMI) occasionally returns an
            # empty or partial list. Read as "everything died", that made the
            # watchdog start a second supervisor on 8 Oct while the first and
            # its training run were alive. The watchdog is itself a python
            # process, so a list without our own pid is a failed query: skip
            # the round instead of acting on it.
            ps0 = python_procs()
            if os.getpid() not in {p for p, _ in ps0}:
                time.sleep(POLL)
                continue
            # runs/PAUSE: the user wants the GPU for something else. Launch
            # nothing until the file is deleted; the queue resumes from each
            # run's <config>_last.pt afterwards.
            if (ROOT / "runs" / "PAUSE").exists():
                if not standby:
                    say("PAUSED: runs/PAUSE exists -- not launching anything")
                    standby = True
                time.sleep(POLL)
                continue
            holder = lock_holder()
            if (holder and holder != os.getpid()
                    and any(p == holder and "watchdog.py" in c for p, c in ps0)):
                if not standby:
                    say(f"standby: watchdog {holder} is active")
                    standby = True
                prev_jobs = None
                time.sleep(POLL)
                continue
            LOCK.write_text(str(os.getpid()))
            if standby:
                say("taking over: the active watchdog is gone")
                standby = False
            cur_jobs = job_dirs(ps0)
            if prev_jobs is not None:
                report_job_change(prev_jobs, cur_jobs)
            prev_jobs = cur_jobs
            ps = python_procs()
            if os.getpid() not in {p for p, _ in ps}:
                time.sleep(POLL)
                continue
            sup = [p for p, c in ps if "run_ctkd.py" in c
                   and "--pending" not in c and "--summarize" not in c]
            work = [p for p, c in ps
                    if "train_progressive.py" in c or "eval_tta.py" in c]

            if not sup:
                n = pending()
                if n:
                    launches = [t for t in launches if time.time() - t < 3600]
                    if len(launches) >= 3:
                        say("ALERT 3 relaunches in the last hour and still "
                            "dying -- not relaunching, needs a look")
                    else:
                        launch_supervisor()
                        launches.append(time.time())
                        say(f"RELAUNCH supervisor ({n} jobs pending, "
                            f"{len(work)} training process alive)")
                elif n == 0 and time.time() - told_empty > 3600:
                    say("IDLE queue is empty and nothing is running")
                    told_empty = time.time()
                no_work_since = None
                last_gpu_active = time.time()
            else:
                if work:
                    no_work_since = None
                elif no_work_since is None:
                    no_work_since = time.time()
                elif time.time() - no_work_since > 900:
                    say("ALERT supervisor alive but nothing has been training "
                        "for 15 min -- killing it so it restarts")
                    for p in sup:
                        subprocess.run(["taskkill", "/F", "/PID", str(p)],
                                       capture_output=True)
                    no_work_since = None
                # A training epoch is bursty (~8 s near 0 % while validation
                # waits on image decoding, then a burst near 100 %), so one
                # reading per minute can land in the quiet phase every time.
                # Judge the PEAK over a 45 s window instead, and alert only if
                # no window has shown any real load for 20 minutes.
                g = gpu_peak() if work else None
                if g is None or g >= 5:
                    last_gpu_active = time.time()
                elif time.time() - last_gpu_active > 1200:
                    say(f"ALERT GPU peak {g}% for 20 min while a job is "
                        f"running (possible hang; the run's own stall guard "
                        f"acts at 30 min without log output)")
                    last_gpu_active = time.time()
        except Exception as e:                    # the watchdog itself must not die
            say(f"WARN loop error: {type(e).__name__}: {e}")
        time.sleep(POLL)


if __name__ == "__main__":
    main()
