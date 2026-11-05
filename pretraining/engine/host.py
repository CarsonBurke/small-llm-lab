"""Keep a training step's CPU path running when the machine is oversubscribed.

A step's host work is serial: the main thread dispatches each part and the
autograd thread its backward, and the GPU idles once they stop feeding it. Under
outside load those two threads wait in the run queue. At load 90 a byte family's
step went from 1.9 s to about 3 s with the GPU at half utilization, and step time
tracked run-queue wait (r = 0.95), not swap or memory pressure. Nice values do
not clear it: other work here can sit at -8, and -11 is the floor.

So the two threads take the lowest real-time priority. It preempts only ordinary
tasks, and worker threads stay as they are, so the rest of the machine keeps
the other cores. Doing this after the first backward is what makes it selective:
the autograd thread exists by then, and threads don't inherit it.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

REALTIME_PRIORITY = 1
AUTOGRAD_THREAD_PREFIX = "pt_autograd"


def step_threads() -> list[int]:
    """Native ids of the threads on a step's serial CPU path: the calling
    thread, and the autograd engine's threads."""
    tids = {threading.get_native_id()}
    for task in Path(f"/proc/{os.getpid()}/task").iterdir():
        try:
            if (task / "comm").read_text().startswith(AUTOGRAD_THREAD_PREFIX):
                tids.add(int(task.name))
        except OSError:  # the thread exited while listing
            continue
    return sorted(tids)


def prioritize_step_threads() -> dict[str, int | str]:
    """Move the step's threads to round-robin real time. A machine that does not
    allow it runs as before and says so, since this changes no result."""
    tids = step_threads()
    param = os.sched_param(REALTIME_PRIORITY)
    try:
        for tid in tids:
            os.sched_setscheduler(tid, os.SCHED_RR, param)
    except PermissionError as error:
        return {"realtime_threads": 0, "realtime_error": str(error)}
    return {"realtime_threads": len(tids), "realtime_priority": REALTIME_PRIORITY}
