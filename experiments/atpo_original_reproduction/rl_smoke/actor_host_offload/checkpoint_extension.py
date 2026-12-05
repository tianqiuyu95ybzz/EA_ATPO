"""Extend the time window for a live, progressing checkpoint, keeping memory and I/O guards."""
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

import closure_watchdog as watchdog
import memory_guard

root = Path(__file__).resolve().parent
parent, child = map(int, sys.argv[1:])
assert os.getuid() == Path(f"/proc/{parent}").stat().st_uid == Path(f"/proc/{child}").stat().st_uid
assert Path(f"/proc/{parent}/cwd").resolve() == root
assert b"closure_watchdog.py" in Path(f"/proc/{parent}/cmdline").read_bytes()
assert child in watchdog.own_tree(parent, watchdog.process_table()) and child != parent
assert "stage=trainer.checkpoint.enter" in watchdog.WATCH.read_text()
assert not memory_guard.unsafe(memory_guard.snapshot())
parent_fd = os.pidfd_open(parent)
child_fd = os.pidfd_open(child)
poller = select.poll()
poller.register(child_fd, select.POLLIN)


class LiveLauncher:
    pid = child

    def poll(self):
        return 0 if poller.poll(0) else None

    def wait(self, timeout):
        if not poller.poll(int(1000 * timeout)):
            raise subprocess.TimeoutExpired("ppo launcher", timeout)


launcher = LiveLauncher()
with (root / "log" / "checkpoint-extension.log").open("a", buffering=1) as log:
    def note(line):
        print(time.strftime("%FT%T%z"), line, file=log, flush=True)
    def stop(proc, record):
        table = watchdog.process_table()
        watchdog.terminate(proc, table, watchdog.own_tree(proc.pid, table), record)

    memory_log = (root / "log" / "memory.log").resolve().with_name("checkpoint-memory.log")
    tripped, guard = memory_guard.start(launcher, memory_log, stop)
    deadline = time.monotonic() + 3600
    pressure_since = None
    paused = False
    try:
        for _ in range(30):
            if memory_log.is_file() and memory_log.stat().st_size:
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("Replacement memory guard did not start")
        assert not tripped.is_set() and launcher.poll() is None
        signal.pidfd_send_signal(parent_fd, signal.SIGSTOP)
        paused = True
        note(f"checkpoint supervisor active, child={child}")
        while launcher.poll() is None and not tripped.is_set():
            table = watchdog.process_table()
            blocked = any(table[p][1].startswith("D") for p in watchdog.own_tree(child, table))
            line = Path("/proc/pressure/io").read_text().splitlines()[1]
            now = time.monotonic()
            if float(line.split()[1].split("=")[1]) >= 90 and blocked:
                pressure_since = now if pressure_since is None else pressure_since
            else:
                pressure_since = None
            if now >= deadline or (pressure_since is not None and now - pressure_since >= 75):
                note(f"checkpoint stopped by deadline or I/O pressure: {line}")
                stop(launcher, note)
                break
            time.sleep(2)
        if tripped.is_set():
            guard.join(timeout=22)
            note("checkpoint stopped by memory guard")
    finally:
        if paused:
            signal.pidfd_send_signal(parent_fd, signal.SIGCONT)
        os.close(parent_fd)
        os.close(child_fd)
