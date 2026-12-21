#!/usr/bin/env bash
# Runs an env program and a model program against each other: run-pair.sh <env> <model>
set -euo pipefail

address="127.0.0.1:$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')/env"
"$1" "$address" &
env=$!
trap 'kill -9 $env 2>/dev/null || true' EXIT
output="$("$2" "$address")"
echo "$output"
[ "$(grep -cE '^seed [789]: [0-9]+ steps, reward -' <<<"$output")" = 3 ]
kill -INT $env
wait $env
trap - EXIT
