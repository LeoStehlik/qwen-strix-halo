#!/bin/bash
set -eo pipefail
export STRATA_DF2_TIMING=1 GC_RING=1 GC_DOT=2
src=$1
shift
if [[ ! -s "$N/runs/$src/stepwise.bin" ]];then (cd "$N";"$FPY" -B expand.py "$src");fi
for test in "$@"; do
 mkdir -m700 "$test"
 (
 cd "$test"
 name=$(echo "$test"|cut -d_ -f1)
 export GC_PICKS=$(echo "$test"|cut -d_ -f2)
 vocab="$FLVOC"
 if [[ $name != p1 ]] && [[ $name != base ]]; then vocab="$N/out/$name.voc";fi
 if [[ $name = f248320 ]];then export STRATA_DF2_HEAD=native;fi
 if [[ $name != base && $GC_PICKS != 0 ]];then export GOLDCREST_FLASH_PROJECTION="$N/out/$name.bin";fi
 export GC_FLASH_PAIR=pairs
 echo "START $test"
 "$N"/out/shot16 "$SHARD1" "$FLASHD" "$vocab" "$N/runs/$src/stepwise.bin" >worker.log 2>err
 tail -1 worker.log
 grep 'ms_gpu/rd' err|tail -1
 sha256sum results pairs
 )
done
