# Python Examples

Each example is small and copyable, and shares the repository environment. Run any of them with `uv run python examples/python/<dir>/<file>.py` from the repository root. Examples that need their own lockfile are demos and live in the separate `rlmesh-examples` repository, not here.

Most server/client examples default to `127.0.0.1:5555`; start the server in one terminal and the client in another.

- [`quickstart/`](quickstart): the canonical loop — serve an env, connect an evaluator.
- [`adapters/`](adapters): tag an env, then run a model against it through a resolved IO adapter.
- [`robots/`](robots): run a model on a robot, in shadow first (`shadow_first.py`), with the steps to take on a real one, and the latency bench of a robot and a model in Python (`session_bench.py`).
