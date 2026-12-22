#!/usr/bin/env bash
set -euo pipefail

CC="${CC:-zig cc}"
CXX="${CXX:-zig c++}"
quiet=()
case "$CXX" in *zig*) quiet=(-Wno-nullability-completeness -Wno-unused-command-line-argument) ;; esac

mise run release:cpp:package
version="$(tr -d '\r' <Cargo.toml | sed -n 's/^version = "\(.*\)"/\1/p' | head -1)"
tarball="target/capi-pkg/rlmesh-$version-$(rustc -vV | sed -n 's/host: //p').tar.gz"
if [ ! -f "$tarball" ]; then
  echo "test:cpp:package: release:cpp:package did not write $tarball" >&2
  exit 1
fi
name="$(basename "$tarball" .tar.gz)"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
tar -C "$tmp" -xzf "$tarball"
pkg="$tmp/$name"
examples=examples/cpp

echo "==> pkg-config: build the C++ examples against the installed package"
flags="$(PKG_CONFIG_PATH="$pkg/lib/pkgconfig" pkg-config --cflags --libs rlmesh)"
for example in cpp_env cpp_model; do
  $CXX -std=c++20 "${quiet[@]}" $flags -Wl,-rpath,"$pkg/lib" "$examples/$example.cpp" -o "$tmp/$example"
done
cpp/tools/run-pair.sh "$tmp/cpp_env" "$tmp/cpp_model"

if command -v cmake >/dev/null 2>&1; then
  echo "==> cmake find_package: configure + build native examples against the package"
  cmake -S examples/cpp/consumer -B "$tmp/build" \
    -DCMAKE_PREFIX_PATH="$pkg" -DCMAKE_BUILD_RPATH="$pkg/lib" \
    -DCMAKE_C_COMPILER="${CC// /;}" -DCMAKE_CXX_COMPILER="${CXX// /;}" >/dev/null
  cmake --build "$tmp/build" >/dev/null
  echo "==> cmake find_package: the examples run against each other"
  cpp/tools/run-pair.sh "$tmp/build/c_env" "$tmp/build/cpp_model"
  cpp/tools/run-pair.sh "$tmp/build/cpp_env" "$tmp/build/cpp_model"

  echo "==> cmake FetchContent: configure + build native examples from the tarball URL"
  sha="$(cut -d' ' -f1 "$tarball.sha256")"
  cmake -S examples/cpp/consumer -B "$tmp/build-fetch" \
    -DRLMESH_PACKAGE_URL="file://$PWD/$tarball" -DRLMESH_PACKAGE_SHA256="$sha" \
    -DCMAKE_C_COMPILER="${CC// /;}" -DCMAKE_CXX_COMPILER="${CXX// /;}" >/dev/null
  cmake --build "$tmp/build-fetch" >/dev/null
  cpp/tools/run-pair.sh "$tmp/build-fetch/c_env" "$tmp/build-fetch/cpp_model"

  echo "==> cmake: find_package(rlmesh) then add_subdirectory of the same package"
  mkdir -p "$tmp/both"
  cat > "$tmp/both/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.20)
project(rlmesh_both C CXX)
find_package(rlmesh CONFIG REQUIRED)
add_subdirectory("${RLMESH_PACKAGE_DIR}" rlmesh_package)
add_executable(c_env "${RLMESH_EXAMPLES}/c_env.c")
target_link_libraries(c_env PRIVATE rlmesh::rlmesh)
EOF
  cmake -S "$tmp/both" -B "$tmp/build-both" -DCMAKE_PREFIX_PATH="$pkg" \
    -DRLMESH_PACKAGE_DIR="$pkg" -DRLMESH_EXAMPLES="$PWD/examples/c" \
    -DCMAKE_C_COMPILER="${CC// /;}" -DCMAKE_CXX_COMPILER="${CXX// /;}" >/dev/null
else
  echo "==> cmake not found — skipping find_package leg (pkg-config leg proved the package)"
fi
echo "==> test:cpp:package OK"
