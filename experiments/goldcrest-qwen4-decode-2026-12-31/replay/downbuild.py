from pathlib import Path

src = Path(__file__).absolute().parent
s = (
    (src / "gu_probe.cpp")
    .read_text()
    .replace(
        "#include <hip/hip_runtime.h>",
        """#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
namespace {
#include "wave_common.inc"
#include "down.inc"
}""",
    )
)
s = (
    s[: s.index("int main(")]
    + "int main(){\n"
    + s[s.index("    auto L=") : s.index("        std::vector<uint8_t> z")]
)
s = s.replace(
    "// Verify the routed expert's actual Q8_1 intermediate, including ds, in the",
    "// Compare down projection algorithms at unchanged packed inputs using the",
)
s = s.replace(
    "hipMalloc(&out,maxgroups*2048*4)", "hipMalloc(&out,maxgroups*2048*4+128)"
)
s = s.replace("native_expert_set_mode(8,1)", "native_expert_set_mode(8,0)")
s += Path(src / "down_body.inc").read_text()
(src / "down_probe.cpp").write_text(s)
exec((src / "wavebuild.py").read_text().replace("wave_probe", "down_probe"))
