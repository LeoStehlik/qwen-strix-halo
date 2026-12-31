import sys
from pathlib import Path

src = Path(__file__).absolute().parent
b = Path(sys.argv[1]).resolve()
s = (b / "strata/engine/src/kernels/cuda/s26_tsum.cuh").read_text()
(src / "rows_sum.inc").write_text(s[s.index("namespace strata::kernels::s26ts") :])
exec((src / "hcbuild.py").read_text().replace("hcbench", "rows_probe"))
