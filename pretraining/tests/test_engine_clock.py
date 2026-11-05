import pytest

from pretraining.engine.clock import WindowClock


def test_a_quiet_run_is_charged_its_wall_time():
    clock = WindowClock()
    assert [clock.close(10 + i / 10, 10) for i in range(5)] == pytest.approx([10 + i / 10 for i in range(5)])


def test_contention_is_charged_at_the_tolerance_of_the_median():
    clock = WindowClock(tolerance=1.15)
    for _ in range(3):
        clock.close(10.0, 10)
    assert clock.close(23.0, 10) == pytest.approx(11.5)
    assert clock.charge(23.0, 5) == pytest.approx(5.75)


def test_a_window_below_the_median_is_charged_what_it_took():
    clock = WindowClock()
    clock.close(10.0, 10)
    assert clock.close(8.0, 10) == 8.0


def test_a_cost_that_really_rises_moves_the_median():
    clock = WindowClock()
    charged = [clock.close(seconds, 10) for seconds in [10.0, 10.0, 20.0, 20.0, 20.0, 20.0]]
    assert charged[-1] == 20.0


def test_the_first_window_and_an_empty_window_are_charged_in_full():
    clock = WindowClock()
    assert clock.charge(30.0, 10) == 30.0
    clock.close(10.0, 10)
    assert clock.charge(30.0, 0) == 30.0
