#!/usr/bin/env bash
# install-tools.sh TOOL...: installs tools of mise.toml at their locked versions, and outlives a dead mirror.
# mise takes Zig from a random mirror and does not try another when the signature fails to come.
set -euo pipefail

[ $# -gt 0 ] || { echo "usage: install-tools.sh TOOL..." >&2; exit 2; }

for attempt in 1 2 3; do
  if [ "$attempt" = 3 ]; then
    export MISE_ZIG_USE_COMMUNITY_MIRRORS=false # ziglang.org itself
  fi
  if mise install --locked "$@"; then
    exit 0
  fi
  echo "::warning::tool install, attempt $attempt of 3, failed" >&2
done
echo "tools not installed: $*" >&2
exit 1
