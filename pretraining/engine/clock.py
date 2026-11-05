"""What a run's training clock charges for the time it measured.

Experiments share a machine with work outside the queue, and the GPU queue only
excludes other queued jobs. A busy host slows a stretch of steps, and a wall clock
charges that to whichever arm was running, so it loses steps for a reason unrelated
to the model. A step's cost is the model's, so a window far above the run's median
is contention: it is charged the tolerance times that median. A cost that really
rises still moves the median, and the wall time is logged beside the charged time.
"""

from __future__ import annotations

import statistics


class WindowClock:
    def __init__(self, tolerance: float = 1.15):
        self.tolerance = tolerance
        self.window_means: list[float] = []

    def charge(self, seconds: float, steps: int) -> float:
        """The cost of ``seconds`` over the open window's ``steps``."""
        if not self.window_means or not steps:
            return seconds
        return min(seconds, self.tolerance * statistics.median(self.window_means) * steps)

    def close(self, seconds: float, steps: int) -> float:
        charged = self.charge(seconds, steps)
        self.window_means.append(seconds / steps)
        return charged
