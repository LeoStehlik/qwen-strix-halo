"""Decode the AMD code object metadata emitted by llvm-readobj --notes."""

import json
import re
import sys
from pathlib import Path


def parse(src):
    stats = {}
    for block in src.split("  - .args:")[1:]:
        d = dict(re.findall(r"^    \.(\w+):[ ]+(\S+)", block, flags=re.M))
        nm = d["name"]
        kind = next(
            (
                k
                for k in (
                    "gr_down_q8_fast",
                    "gr_up_q8_q32",
                    "halo_q8_dn",
                    "halo_q8_tail",
                    "native_gu_fused",
                    "native_down_lds",
                )
                if k in nm
            ),
            None,
        )
        if not kind:
            continue
        num = tuple(map(int, re.findall("L[ib](\\d+)E", nm)))
        stats[kind + "-" + ".".join(map(str, num))] = [
            int(d[k])
            for k in (
                "vgpr_count",
                "vgpr_spill_count",
                "private_segment_fixed_size",
                "group_segment_fixed_size",
                "max_flat_workgroup_size",
                "sgpr_count",
                "sgpr_spill_count",
            )
        ]
    return stats


if __name__ == "__main__":
    print(json.dumps(parse(Path(sys.argv[1]).read_text()), sort_keys=True))
