import threading
from concurrent.futures import ThreadPoolExecutor

from live_support import wait_until
from rlmesh._models._calls import ModelCalls


def test_close_follows_admitted_predicts_and_hooks_in_order() -> None:
    calls = ModelCalls()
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
        wait_until("call 1 to queue", lambda: calls._next_ticket == 1)
        queued = [pool.submit(calls.call, lambda: log.append("predict"))]
        wait_until("call 2 to queue", lambda: calls._next_ticket == 2)
        queued.append(pool.submit(calls.hook, lambda: log.append("hook")))
        wait_until("call 3 to queue", lambda: calls._next_ticket == 3)
        shut = pool.submit(close)
        wait_until("the close to start", lambda: calls.closed)
        release.set()
        for future in [first, *queued, shut]:
            future.result(timeout=3)
    assert log == ["active", "predict", "hook", "close"]
