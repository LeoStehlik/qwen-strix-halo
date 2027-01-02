#!/usr/bin/env bash
# Compile probes from the lab build's variant. No GPU is needed to compile.
set -euo pipefail
umask 077
: "${ROCM_PATH:?set ROCM_PATH to your ROCm SDK}"
here=$(cd "$(dirname "$0")" && pwd)
cd "$1"
variant=$(cat variant)
c=$ROCM_PATH
e=$PWD/build/tree/engine
export LD_LIBRARY_PATH="$c/lib:$c/lib/rocm_sysdeps/lib"
cp "$here"/src/* .
hip=("$c/llvm/bin/clang++" -std=c++20 -O3 --rocm-path="$c" --offload-arch=gfx1151 -x hip)
headers=(-DSTRATA_USE_HIP=1 -I"$e/include" -I"$e/third_party/ggml" -I"$e/include/strata/hip_compat")
compat=(-include "$e/include/strata/hip_compat/cuda_runtime.h")
lib=(-L"$c/lib" -Wl,-rpath-link,"$c/lib/rocm_sysdeps/lib" -lamdhip64)
blas=(-lhipblas -lhipblaslt)
host=(g++ -D__HIP_PLATFORM_AMD__ -I"$c/include" -O3)
link_probe() {
    local name=$1
    shift
    "${host[@]}" -std=c++20 -fopenmp -ffp-contract=off "${headers[@]}" "$@" \
        -Wl,--start-group build/out/libstrata_{kernels,kernels_cpu,quant,core}.a -Wl,--end-group \
        "${lib[@]}" "${blas[@]}" -o "out/$name"
}
case "$variant" in
    stock)
        for f in mbench1 lob1; do "${hip[@]}" "$f.hip" "${lib[@]}" -o "out/$f"; done
        "${hip[@]}" "${headers[@]}" -DSTRATA_WITH_LOOP=1 -I"$e/src/kernels/cuda" "${compat[@]}" qbench.hip "${lib[@]}" -o out/q1
        link_probe exp0 exp0.cpp
        for f in gate extra; do "${hip[@]}" "${headers[@]}" "${compat[@]}" -c "$f.hip" -o "out/$f.o"; done
        link_probe exp1 exp1.cpp out/extra.o
        link_probe gu1 gate.cpp out/gate.o
        ;;
    p03)
        for f in gdn20 gdn21 gdn22 route23 ws24 ab25 bf27 h29 q32; do
            "${hip[@]}" "${headers[@]}" -DSTRATA_WITH_LOOP=1 -I"$e/src/kernels/cuda" "${compat[@]}" "$f.hip" "${lib[@]}" -o "out/$f"
        done
        ;;
    v1)
        "${host[@]}" -std=c++17 check.cpp build/out/libstrata_kernels.a "${lib[@]}" -o out/check1
        ;;
    r5|r7|r17|r26)
        exe=hc${variant:1}
        if [[ $variant == r17 ]]; then exe=h17; fi
        if [[ $variant == r26 ]]; then exe=h26; fi
        "${host[@]}" -std=c++20 -I"$e/include" hc.cpp build/out/libstrata_kernels.a "${lib[@]}" "${blas[@]}" -o "out/$exe"
        ;;
    r11) link_probe sel1 qsa.cpp ;;
    r13) python3 -ISB maketool.py shot ;;
    r15|r16) python3 -ISB maketool.py "shot${variant:1}" ;;
    *) echo "No isolated probe uses $variant" >&2; exit 2 ;;
esac
