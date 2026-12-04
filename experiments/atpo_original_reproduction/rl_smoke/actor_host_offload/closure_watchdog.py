"""Bound the smoke without touching the existing patient service."""

import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time
import memory_guard


ROOT = Path(__file__).resolve().parent
WATCH = ROOT / "log" / "watchdog.log"
STATUS = ROOT / "log" / "ppo.status"
RAW = ROOT / "log" / "ppo.log.tmp"
MARKER = re.compile(r"ts=([0-9.]+) pid=(\d+) event=([a-z_.]+)(?: rank=(\d+))?")


def alarm(msg):
    with WATCH.open("a") as dest:
        print(time.strftime("%FT%T%z"), msg, file=dest, flush=True)


def process_table():
    result = subprocess.check_output(["ps", "-u", str(os.getuid()), "-o", "pid=,ppid=,stat=,wchan="], text=True)
    return {int(pid): (int(parent), state, wait)
            for pid, parent, state, wait in map(str.split, result.splitlines())}


def own_tree(root, table):
    pids = {root}
    while True:
        children = {pid for pid, row in table.items() if row[0] in pids}
        if children <= pids:
            return pids & table.keys()
        pids |= children


def terminate(proc, table, family, log=alarm):
    handles = []
    for pid in family:
        try:
            handles.append((pid, os.pidfd_open(pid)))
        except ProcessLookupError:
            continue
    for pid, handle in handles:
        log(f"stop pid={pid} state={table[pid][1]} wait={table[pid][2]}")
        try:
            signal.pidfd_send_signal(handle, signal.SIGTERM)
        except ProcessLookupError:
            pass
        os.close(handle)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        log("launcher did not exit after SIGTERM; D-state tasks may require storage recovery")


def stages(folders):
    result = {}
    for folder in folders:
        for path in folder.glob("worker-*.out"):
            for line in path.read_text(errors="replace").splitlines():
                if "ATPO_PPO_PHASE" in line:
                    m = MARKER.search(line)
                    if m:
                        time_s, pid, event, rank = m.groups()
                        result[event, rank] = (float(time_s), pid)
    return result


def main():
    os.umask(0o077)
    temp = Path(tempfile.mkdtemp(prefix="atpo-closure."))
    env = dict(os.environ, RAY_TMPDIR=str(temp), ATPO_PPO_PHASE_TRACE="1",
               ATPO_REFERENCE_PREFLIGHT="1", RAY_DEDUP_LOGS="0")
    if memory_guard.unsafe(memory_guard.snapshot()):
        raise RuntimeError("Insufficient safe host memory")
    telemetry = Path(tempfile.mkdtemp(prefix="atpo-memory-", dir="/dev/shm")) / "memory.log"
    telemetry.touch()
    (ROOT / "log" / "memory.log").symlink_to(telemetry)
    alarm(f"Ray logs at {temp}/ray")
    with RAW.open("xb") as output:
        proc = subprocess.Popen(["bash", str(ROOT / "launch_rl_smoke.sh"), "run"],
                                stdout=output, stderr=subprocess.STDOUT, env=env)
        def stop(target, log):
            table = process_table()
            terminate(target, table, own_tree(target.pid, table), log)

        tripped, guard = memory_guard.start(proc, telemetry, stop)
        start = time.monotonic()
        intense_since = None
        seen = set()
        while proc.poll() is None and not tripped.is_set():
            now = time.monotonic()
            marks = stages([temp / "ray" / "session_latest" / "logs"])
            for (event, rank), (_, pid) in sorted(marks.items(), key=lambda item: item[1][0]):
                if (event, rank) not in seen:
                    alarm(f"stage={event} pid={pid} rank={rank or '-'}")
                    seen.add((event, rank))
            table = process_table()
            family = own_tree(proc.pid, table)
            iopsi = Path("/proc/pressure/io").read_text().splitlines()[1]
            full = float(iopsi.split()[1].split("=")[1])
            blocked = [pid for pid in family if table[pid][1].startswith("D")]
            if full >= 90 and blocked:
                if intense_since is None:
                    intense_since = now
            else:
                intense_since = None

            probe = marks.get(("reference_probe.rpc.enter", None))
            passed = ("reference_probe.pass", None) in marks
            reason = None
            if probe and not passed and time.time() - probe[0] >= 120:
                reason = "Reference RPC exceeded 120 seconds"
            elif intense_since is not None and now - intense_since >= 75:
                reason = f"sustained I/O pressure {iopsi}; blocked PID count={len(blocked)}"
            elif not probe and now - start >= 720:
                reason = "initialization exceeded 12 minutes"
            elif now - start >= 1800:
                reason = "Smoke and reload exceeded 30 minutes"
            if reason:
                alarm(reason)
                terminate(proc, table, family)
                STATUS.write_text("124\n")
                return
            time.sleep(5)

    if tripped.is_set():
        guard.join(timeout=25)
        alarm("Memory guard stopped this smoke. See memory.log")
        STATUS.write_text("125\n")
        return
    RAW.rename(ROOT / "log" / "ppo.log")
    STATUS.write_text(f"{proc.returncode}\n")
    alarm(f"launcher exit={proc.returncode}")


if __name__ == "__main__":
    main()
