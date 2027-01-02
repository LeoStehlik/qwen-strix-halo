"""Generate the inputs to test_window.cpp without running a model."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay

for group in replay.load("f248320_4").values():
    pos, made, spent = 0, 16., 380.
    while pos < len(group):
        hit, p = group[pos]
        w = replay.choose("fit", p, min(.072, max(.023, made / spent)))
        got = min(w, 1 + hit, len(group) - pos)
        print(got - 1, w, *p)
        made = .94 * made + got
        spent = .94 * spent + replay.PRICE[w - 1]
        pos += got
