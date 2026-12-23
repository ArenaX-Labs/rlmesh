# RLMesh System Fixtures

The private fixture package installed into clean system-test venvs. It holds the envs, models, artifact checks, and trace drivers used by `tests/system/harness`.

## Adding Fixtures

Add an env under `src/rlmesh_system_fixtures/envs/` and its factory to `_ENV_FIXTURES` in `registry.py`, or a model under `models/` and its policy to `_MODEL_FIXTURES`.

Then reference the keys from `tests/system/profiles/*.toml`:

```toml
model = "my_model.zero"
env = { fixture = "my-env" }
```

Keep heavy optional imports inside the fixture function body so basic profiles remain lightweight.
