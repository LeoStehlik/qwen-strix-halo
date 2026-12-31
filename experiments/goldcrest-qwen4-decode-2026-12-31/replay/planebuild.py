"""Generate a small include with the reference block types and wave reduction."""

import sys
from pathlib import Path

src = Path(__file__).absolute().parent
b = Path(sys.argv[1]).resolve()
s = (b / "strata/engine/src/kernels/cuda/rdna_mmvq.cu").read_text()
a = s.index("struct Q81 {")
z = s.index("__device__ __forceinline__ int dot2(", a)
r = s.index("typedef uint32_t u32_a2_t")
t = s.index("\n}", r) + 2
(src / "wave_common.inc").write_text(s[a:z] + s[r:t] + "\n")
exec((src / "hcbuild.py").read_text().replace("hcbench", "plane_probe"))
