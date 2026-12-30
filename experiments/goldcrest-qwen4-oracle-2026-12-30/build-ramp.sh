#!/usr/bin/env bash
# Isolated standalone experiment, no installation step.
set -euo pipefail
: "${ROCM_PATH:?Set ROCM_PATH to the matching ROCm installation}"
test "$#" -ge 2 || { echo "Usage: build-ramp.sh GOLD_CREST_CHECKOUT NEW_BUILD_DIR [additional CMake options ...]"; exit 2; }
src=$(realpath "$1")
out=$(realpath -m "$2")
here=$(cd "$(dirname "$0")" && pwd)
test "$(git -C "$src" rev-parse HEAD)" = b448e7ee97749090d8f13c1dade78a0b9902281a
bash "$src/tools/tiercel/build-pinned.sh" qwen4-wide "$out" "${@:3}"
test "$(cat "$out/engine-source.txt")" = 5e4005bb91e3364f56bad1de4648ff3a251799d9
printf '%s  %s\n' 9cc8a1b4912251da157ca715b94a85c11c35fc5b99d186e4e1b7135b7c40499a "$out/out/strata" | sha256sum -c -
patch -p1 --fuzz=0 -d "$out/strata" < "$here/prefix-ramp.patch"
cmake --build "$out/build/out" -j "${JOBS:-3}" --target strata
test "$("$out/out/strata" --geometry)" = q4_lite
sha256sum "$out/out/strata"
