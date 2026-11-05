"""What a run's training clock charges for the time it measured.

Experiments share a machine with work outside the queue, and the GPU queue only
excludes other queued jobs. A busy host slows stretches of steps, and a wall clock
charges that to whichever arm was running, so it loses steps for a reason unrelated
to the model. Heavy contention lifts the median too, while the fastest recent
windows stay near the model's cost, so a window is charged at most slightly above
those. Looking back over only some windows lets a cost that really rises, such as a
router's capacity, reach the charge, and a run's first windows are charged in full
because its capacity is still settling. The wall time is logged beside the charge.

Backtested on recorded windows of the GPT-2 control: a quiet run keeps its 523
steps, and two contended ones reach about 516 and 503 where a median reached 488
and 471.
"""

from __future__ import annotations

TOLERANCE = 1.03
LOOKBACK = 16
SETTLING = 6


class WindowClock:
    def __init__(self):
        self.window_means: list[float] = []

    def charge(self, seconds: float, steps: int) -> float:
        """The cost of ``seconds`` over the open window's ``steps``."""
        if len(self.window_means) < SETTLING or not steps:
            return seconds
        recent = sorted(self.window_means[-LOOKBACK:])
        return min(seconds, TOLERANCE * recent[len(recent) // 10] * steps)

    def close(self, seconds: float, steps: int) -> float:
        charged = self.charge(seconds, steps)
        self.window_means.append(seconds / steps)
        return charged
