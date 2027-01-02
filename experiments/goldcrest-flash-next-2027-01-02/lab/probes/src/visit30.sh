#!/bin/bash
set -euo pipefail
export STRATA_DF2_TIMING=1 GC_RING=1 GC_DOT=2 GC_PICKS=4 STRATA_DF2_HEAD=native GC_FLASH_PAIR=pairs
export GOLDCREST_FLASH_PROJECTION="$N/out/f248320.bin"
old=$1;new=$2;shift 2
cmd="$VISIT"
if [[ ! -s "$N/runs/$old/stepwise.bin" ]];then (cd "$N";"$FPY" -B expand.py "$old");fi
if [[ ! -s "$N/runs/$new/stepwise.bin" ]];then (cd "$N";"$FPY" -B expand.py "$new");fi
for test in "$@"; do
 mkdir -m700 "$test"
 (
 cd "$test"
 case "$test" in early|first) f=1;;late) f=0;;half) f=0.5;;prior) f=0.75;;recent) f=0.25;;*)exit 1;;esac
 echo START "$test"
 "$FPY" -IB "$cmd" "$N/runs/$old/stepwise.bin" "$N/runs/$new/stepwise.bin" visit.bin --fraction "$f"
 "$N"/out/shot16 "$SHARD1" "$FLASHD" "$N/out/f248320.voc" visit.bin >worker.log 2>err
 tail -1 worker.log
 grep 'ms_gpu/rd' err|tail -1
 sha256sum results pairs
 rm visit.bin
 )
done
