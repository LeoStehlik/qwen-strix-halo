#!/bin/bash
set -eo pipefail
export STRATA_DF2_TIMING=1
i=0
for test in "$@"; do
 mkdir -m700 "$i-$test"
 (
 cd "$i-$test"
 export GC_RING=${test:0:1} GC_DOT=${test:1:1}
 if [[ ${test:2} = 1 ]]; then export GOLDCREST_FLASH_PROJECTION="$N/out/p1.bin";fi
 echo "START $i $test"
 "$N"/out/shot "$SHARD1" "$FLASHD" "$FLVOC" "$N/runs/dtaps/calls.bin" >worker.log 2>err
 tail -1 worker.log
 grep 'ms_gpu/rd' err|tail -1
 sha256sum results
 )
 i=$((i+1))
done
