ARG BASE=python:3.12-slim
FROM ${BASE} AS base
COPY *.whl /tmp/wheels/
RUN pip install --no-cache-dir /tmp/wheels/*.whl gymnasium numpy && rm -rf /tmp/wheels
WORKDIR /app

FROM base AS env
COPY env_entrypoint.py entrypoint.py
ENTRYPOINT ["python", "entrypoint.py"]

FROM base AS model
COPY model_entrypoint.py entrypoint.py
ENTRYPOINT ["python", "entrypoint.py"]

FROM base AS exits
COPY exits.py entrypoint.py
ENTRYPOINT ["python", "entrypoint.py"]

FROM base AS raises
COPY raises.py entrypoint.py
ENTRYPOINT ["python", "entrypoint.py"]
