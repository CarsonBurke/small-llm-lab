import os
import threading

from pretraining.engine import host


def test_step_threads_are_the_caller_and_autograd_only():
    ready, release = threading.Event(), threading.Event()
    names: list[int] = []

    def run(name):
        with open(f"/proc/self/task/{threading.get_native_id()}/comm", "w") as comm:
            comm.write(name)
        names.append(threading.get_native_id())
        if len(names) == 2:
            ready.set()
        release.wait()

    threads = [threading.Thread(target=run, args=(name,)) for name in ("pt_autograd_0", "pool_worker")]
    for thread in threads:
        thread.start()
    ready.wait()
    autograd, worker = names if open(f"/proc/self/task/{names[0]}/comm").read().startswith("pt_autograd") else names[::-1]
    try:
        assert host.step_threads() == sorted({threading.get_native_id(), autograd})
        assert worker not in host.step_threads()
    finally:
        release.set()
        for thread in threads:
            thread.join()


def test_prioritize_sets_round_robin_on_each_thread(monkeypatch):
    calls = []
    monkeypatch.setattr(host, "step_threads", lambda: [11, 22])
    monkeypatch.setattr(os, "sched_setscheduler", lambda tid, policy, param: calls.append((tid, policy, param.sched_priority)))
    assert host.prioritize_step_threads() == {"realtime_threads": 2, "realtime_priority": 1}
    assert calls == [(11, os.SCHED_RR, 1), (22, os.SCHED_RR, 1)]


def test_a_machine_that_refuses_reports_it(monkeypatch):
    def refuse(tid, policy, param):
        raise PermissionError("no rtprio")

    monkeypatch.setattr(os, "sched_setscheduler", refuse)
    report = host.prioritize_step_threads()
    assert report["realtime_threads"] == 0
    assert "no rtprio" in report["realtime_error"]
