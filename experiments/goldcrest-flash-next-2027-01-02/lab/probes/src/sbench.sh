#!/bin/bash
set -euo pipefail
"$N"/out/sel1 0 0 write
"$N"/out/sel1 1 1 read
"$N"/out/sel1 1 0 read
"$N"/out/sel1 0 1 read
"$N"/out/sel1 0 0 read
