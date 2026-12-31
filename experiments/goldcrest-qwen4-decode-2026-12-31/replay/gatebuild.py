"""Generate the grouped Q8 gate probe using definitions from the pinned engine tree."""

import sys
from pathlib import Path

src = Path(__file__).absolute().parent
b = Path(sys.argv[1]).resolve()
s = (b / "strata/engine/src/kernels/cuda/iq_kernels.cu").read_text()
i = s.index("__device__ __forceinline__ float warp_sum(float v)")
j = s.index("\n}", s.index("__device__ __forceinline__ float warp_max(float v)", i)) + 2
(src / "gate_reduce.inc").write_text("#define STRATA_IQ_W32_DPP 1\n" + s[i:j] + "\n")
f = (b / "strata/engine/include/strata/kernels/q8_1_finite.hpp").read_text()
(src / "gate_finite.inc").write_text(
    f.replace("#include <cuda_fp16.h>", "#include <hip/hip_fp16.h>")
)
s = (
    (src / "gu_probe.cpp")
    .read_text()
    .replace(
        "#include <hip/hip_runtime.h>",
        """#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <type_traits>
#include <cmath>
#include "gate_finite.inc"
using namespace strata::kernels;
namespace {
#include "wave_common.inc"
#include "gate_reduce.inc"
#include "gate.inc"
}""",
    )
)
s = (
    s[: s.index("int main(")]
    + "int main(){\n"
    + s[s.index("    auto L=") : s.index("        std::vector<uint8_t> z")]
)
s += Path(src / "gate_body.inc").read_text()
(src / "gate_probe.cpp").write_text(s)
exec((src / "wavebuild.py").read_text().replace("wave_probe", "gate_probe"))
