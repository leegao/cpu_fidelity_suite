#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/build"
mkdir -p "${OUT_DIR}"

SRCS=(
  "${ROOT_DIR}/src/main.cpp"
  "${ROOT_DIR}/src/platform.cpp"
  "${ROOT_DIR}/src/bb_gen.cpp"
  "${ROOT_DIR}/src/tasks_int_bit.cpp"
  "${ROOT_DIR}/src/tasks_mem_fp.cpp"
  "${ROOT_DIR}/src/tasks_simd.cpp"
  "${ROOT_DIR}/src/tasks_sys_alg.cpp"
  "${ROOT_DIR}/src/tasks_ext.cpp"
)

FLAGS=(-std=c++17 -O2 -Wall -Wextra -Wno-unused-function -Wno-psabi -ffp-contract=off -fno-fast-math -msse2 -I"${ROOT_DIR}/src")

if command -v x86_64-w64-mingw32-g++ >/dev/null 2>&1; then
  echo "[build_win64] Building static PE32+ executable with x86_64-w64-mingw32-g++..."
  x86_64-w64-mingw32-g++ "${FLAGS[@]}" "${SRCS[@]}" \
    -static -static-libgcc -static-libstdc++ -pthread \
    -o "${OUT_DIR}/cpu_fidelity_suite.exe"
elif command -v clang++ >/dev/null 2>&1; then
  echo "[build_win64] Building PE32+ executable with clang++ --target=x86_64-w64-mingw32..."
  clang++ --target=x86_64-w64-mingw32 "${FLAGS[@]}" "${SRCS[@]}" \
    -static -pthread \
    -o "${OUT_DIR}/cpu_fidelity_suite.exe"
else
  echo "ERROR: Neither x86_64-w64-mingw32-g++ nor clang++ found in PATH." >&2
  echo "Install mingw-w64 (e.g. 'apt-get install g++-mingw-w64-x86-64') or build with MSVC/CMake." >&2
  exit 1
fi

ls -lh "${OUT_DIR}/cpu_fidelity_suite.exe"
file "${OUT_DIR}/cpu_fidelity_suite.exe" || true
