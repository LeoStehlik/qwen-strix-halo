#!/usr/bin/env bash
# Use a clean scratch directory per build. The archive is never modified.
set -euo pipefail
umask 077
if [[ $# -lt 3 ]]; then
    echo "Usage: $0 GOLDCREST VARIANT NEW_WORK_DIR [cmake flags ...]" >&2
    exit 2
fi
: "${ROCM_PATH:?set ROCM_PATH to your ROCm SDK}"
src=$(cd "$1" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
variant=$2
base=ec3b440e6fa0ba48020d2276871242a92d1f96ac
[[ "$variant" =~ ^[a-z0-9]+$ ]]
[[ $variant == stock || -s "$here/patches/$variant.patch" ]]
git -C "$src" cat-file -e "$base^{commit}"
mkdir "$3"
work=$(cd "$3" && pwd)
shift 3
out=$work/build/out
tree=$work/build/tree
mkdir -p "$tree" "$work/out" "$work/runs"
git -C "$src" archive "$base" | tar -xf - -C "$tree"
if [[ $variant != stock ]]; then
    (cd "$tree" && git apply --whitespace=nowarn "$here/patches/$variant.patch")
fi
printf '%s\n' "$variant" > "$work/variant"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib"
launcher="python3;-ISB;$tree/tools/tiercel/hip_cuid.py;$work/build"
flags="--rocm-path=$ROCM_PATH -ffile-prefix-map=$tree/=./"
flash=()
if [[ $variant == p[0-9]* ]]; then flash+=(-DGOLDCREST_FLASH_T2=ON); fi
cmake -S "$tree/engine" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=flash_next -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_FLASH_NEXT_HIP_LOOP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_CONVERSATION_TESTS=ON \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_HIP_FLAGS="$flags" \
  -DCMAKE_HIP_COMPILER_LAUNCHER="$launcher" "${flash[@]}" "$@"
for flag in STRATA_SESSION_SHA256 STRATA_SESSION_URING; do
    grep -q -- "-D$flag" "$out/build.ninja" || { echo "Missing $flag" >&2; exit 1; }
done
cmake --build "$out" -j "${JOBS:-4}" --target strata
cp "$out/strata" "$work/out/$variant"
sha256sum "$work/out/$variant"
