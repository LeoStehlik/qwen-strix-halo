#!/bin/bash
set -eo pipefail
export STRATA_DF2_TIMING=1 GC_RING=1 GC_DOT=2
i=0
for test in "$@"; do
 mkdir -m700 "$i-$test"
 (
 cd "$i-$test"
 name=$(echo "$test"|cut -d_ -f1)
 export GC_PICKS=$(echo "$test"|cut -d_ -f2)
 vocab="$FLVOC"
 if [[ $name != p1 ]] && [[ $name != base ]]; then vocab="$N/out/$name.voc";fi
 if [[ $name != base && $GC_PICKS != 0 ]];then export GOLDCREST_FLASH_PROJECTION="$N/out/$name.bin";fi
 echo "START $i $test"
 "$N"/out/shot15 "$SHARD1" "$FLASHD" "$vocab" "$N/runs/dtaps/calls.bin" >worker.log 2>err
 tail -1 worker.log
 grep 'ms_gpu/rd' err|tail -1
 sha256sum results
 ) || { echo "FAILED $test"; exit 1; }
 i=$((i+1))
done
