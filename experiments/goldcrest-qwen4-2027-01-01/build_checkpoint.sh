#!/usr/bin/env bash
# Build the original experiment. Use Goldcrest's pinned build script for the release.
set -euo pipefail
umask 077
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 GOLDCREST_CHECKOUT EMPTY_BUILD_PATH [extra CMake options ...]" >&2
    exit 2
fi
: "$ROCM_PATH"
here=$(cd "$(dirname "$0")" && pwd)
source_tree=$(realpath -e "$1")
mkdir "$2"
build=$(realpath -e "$2")
shift 2
tree="$build/strata"
out="$build/build/out"
mkdir "$tree"
rev=f9e946e510394565c47e8d0bbc15dbb6af940935
git -C "$source_tree" archive "$rev" | tar -xf - -C "$tree"
patch="$here/lab/patches/sm84.patch"
printf '9f194d075b3fc81269c35132caa0d0b4d4e738de14b0f4c1b40c7159e79ff86a  %s\n' "$patch" | sha256sum --check
(cd "$tree" && git apply --whitespace=nowarn "$patch")
hip_flags="--rocm-path=$ROCM_PATH -ffile-prefix-map=$tree/=./ -ffile-prefix-map=$build/build/src/=./"
launcher="python3;-ISB;$tree/tools/tiercel/hip_cuid.py;$build"
cmake -S "$tree/engine" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_HALO_Q4_BUILD=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON -DSTRATA_FLASH_NEXT_HIP_LOOP=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_CONVERSATION_TESTS=OFF \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_HIP_FLAGS="$hip_flags" \
  -DCMAKE_HIP_COMPILER_LAUNCHER="$launcher" "$@"
for flag in STRATA_SESSION_SHA256 STRATA_SESSION_URING; do
    grep -q -- "-D$flag" "$out/build.ninja" || { echo "Missing $flag. Check liburing and OpenSSL development files." >&2; exit 1; }
done
cmake --build "$out" -j 6 --target strata
sha256sum "$out/strata"
