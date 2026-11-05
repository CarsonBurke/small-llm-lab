import pytest

from pretraining.engine.clock import LOOKBACK, SETTLING, TOLERANCE, WindowClock


def settled(mean: float = 1.0) -> WindowClock:
    clock = WindowClock()
    for _ in range(SETTLING):
        clock.close(10 * mean, 10)
    return clock


def test_a_quiet_run_is_charged_its_wall_time():
    clock = WindowClock()
    seconds = [10 + i / 100 for i in range(LOOKBACK)]
    assert [clock.close(s, 10) for s in seconds] == pytest.approx(seconds)


def test_contention_is_charged_slightly_above_the_fastest_recent_windows():
    clock = settled()
    assert clock.close(23.0, 10) == pytest.approx(10 * TOLERANCE)
    assert clock.charge(23.0, 5) == pytest.approx(5 * TOLERANCE)


def test_contention_covering_most_windows_does_not_lift_the_charge():
    clock = settled()
    for _ in range(SETTLING):
        clock.close(16.0, 10)
    assert clock.charge(16.0, 10) == pytest.approx(10 * TOLERANCE)


def test_a_cost_that_really_rises_reaches_the_charge_within_the_lookback():
    clock = settled()
    charged = [clock.close(20.0, 10) for _ in range(LOOKBACK)]
    assert charged[0] == pytest.approx(10 * TOLERANCE)
    assert charged[-1] == pytest.approx(20.0)


def test_settling_windows_and_an_empty_window_are_charged_in_full():
    clock = WindowClock()
    assert [clock.close(10.0 + 5 * i, 10) for i in range(SETTLING)] == [10.0 + 5 * i for i in range(SETTLING)]
    assert clock.charge(30.0, 0) == 30.0
