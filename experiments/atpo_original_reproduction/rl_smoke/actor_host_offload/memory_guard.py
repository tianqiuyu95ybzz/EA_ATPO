import os
from pathlib import Path
from threading import Event, Thread

GIB = 1024**3
CGROUP = Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice")


def snapshot():
    current = int((CGROUP / "memory.current").read_text())
    available = next(int(line.split()[1]) * 1024 for line in
                     Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    swap = int((CGROUP / "memory.swap.current").read_text())
    events = dict(line.split() for line in (CGROUP / "memory.events").read_text().splitlines())
    return current, available, swap, int(events["high"])


def unsafe(sample):
    return sample[0] >= 230 * GIB or sample[1] <= 30 * GIB


def start(proc, log, stop):
    tripped = Event()

    def monitor():
        with log.open("a", buffering=1) as out:
            while proc.poll() is None:
                try:
                    sample = snapshot()
                    print(f"user_gib={sample[0]/GIB:.2f} available_gib={sample[1]/GIB:.2f} "
                          f"swap_gib={sample[2]/GIB:.2f} high={sample[3]}", file=out)
                    if not unsafe(sample):
                        tripped.wait(1)
                        continue
                    print("Memory limit reached", file=out)
                except (OSError, ValueError, KeyError, StopIteration) as exc:
                    print(f"Memory telemetry unavailable: {exc}", file=out)
                tripped.set()
                stop(proc, lambda line: print(line, file=out))
                return

    thread = Thread(target=monitor, daemon=True)
    thread.start()
    return tripped, thread
