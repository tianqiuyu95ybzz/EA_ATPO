import os
from pathlib import Path
import subprocess
import sys

import closure_watchdog as watchdog
import memory_guard

assert not memory_guard.unsafe(memory_guard.snapshot())
log = Path("log/scale-memory.log")
with Path("log/scale.log").open("xb") as dest:
    proc = subprocess.Popen(sys.argv[1:], stdout=dest, stderr=subprocess.STDOUT, env=os.environ)
    def stop(target, record):
        table = watchdog.process_table()
        watchdog.terminate(target, table, watchdog.own_tree(target.pid, table), record)
    tripped, monitor = memory_guard.start(proc, log, stop)
    code = proc.wait()
    monitor.join(timeout=25)
    Path("log/scale.status").write_text(f"{125 if tripped.is_set() else code}\n")
