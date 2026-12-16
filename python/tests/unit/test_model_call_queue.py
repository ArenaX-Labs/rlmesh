import threading
from concurrent.futures import ThreadPoolExecutor

from rlmesh._models._calls import ModelCalls


def test_close_follows_admitted_predicts_and_hooks_in_order() -> None:
    admitted = {ticket: threading.Event() for ticket in range(3)}
    closing = threading.Event()
    calls = ModelCalls(
        on_admit=lambda ticket: admitted[ticket].set(), on_closing=closing.set
    )
    release = threading.Event()
    log = []

    def predict():
        assert release.wait(2)
        log.append("active")

    def close():
        if calls.begin_close():
            try:
                calls.run_close_hook(lambda: log.append("close"))
            finally:
                calls.finish_close()

    with ThreadPoolExecutor(4) as pool:
        first = pool.submit(calls.call, predict)
        assert admitted[0].wait(2)
        queued = [pool.submit(calls.call, lambda: log.append("predict"))]
        assert admitted[1].wait(2)
        queued.append(pool.submit(calls.hook, lambda: log.append("hook")))
        assert admitted[2].wait(2)
        shut = pool.submit(close)
        assert closing.wait(2)
        release.set()
        for future in [first, *queued, shut]:
            future.result(timeout=3)
    assert log == ["active", "predict", "hook", "close"]
