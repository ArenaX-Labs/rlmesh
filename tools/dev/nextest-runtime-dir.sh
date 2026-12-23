#!/bin/sh
set -eu
if [ -n "${RLMESH_RUNTIME_DIR:-}" ]; then
  exit 0
fi
root=$(cd "$(dirname "$0")/../.." && pwd)
target=${CARGO_TARGET_DIR:-$root/target}
case $target in
  /*) ;;
  *) target=$root/$target ;;
esac
python=$(command -v python3 || command -v python) || {
  echo "nextest-runtime-dir: python3 is not on PATH" >&2
  exit 1
}
# $PPID is the nextest process: the run's directory stays while it lives.
dir=$("$python" "$root/tools/dev/nextest_runtime_dir.py" "$target/rlmesh-test-runtime" "$NEXTEST_RUN_ID" "$PPID")
echo "RLMESH_RUNTIME_DIR=$dir" >> "$NEXTEST_ENV"
