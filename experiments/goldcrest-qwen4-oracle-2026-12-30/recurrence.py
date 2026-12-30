"""Additional sensitivity check. Can requiring repeated gaps reduce speculative probes?

The main measurement uses the original rule. These are separate cost projections.
The two alternatives compare the lengths of the partial rounds. They never see the next proposal.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from guard import Controller, Escape, schedule
from prediction import costs, make


class Near(Controller):
    def __init__(self, delta=0):
        super().__init__()
        self.delta = delta
        self.last = []
        self.probe = False

    def accept(self, k):
        current = self.width
        super().accept(k)
        self.last = (self.last + [(current, k)])[-4:]
        self.probe = False
        if len(self.last) == 4 and all(w == 7 for w, _ in self.last):
            a, b, c, d = [v for _, v in self.last]
            if a == c == 6 and 1 <= b <= 5 and 1 <= d <= 5 and abs(b - d) <= self.delta:
                self.width = 16
                self.probe = True
        return self.width


def run(mask, policy, ms):
    trace = schedule(513, mask, policy)
    assert sum(k + 1 for _, k in trace) == 512
    # Compare each roll-out to the actual base transition, rather than counting all wide batches.
    replay = Controller()
    probes = 0
    for i, (w, k) in enumerate(trace):
        if replay.width != w:
            assert w == 16 and replay.width == 7 and i >= 4
            probes += 1
            replay.width = 16
        replay.accept(k)
    return (
        sum(ms[w] for w, k in trace),
        len(trace),
        sum(w - 1 for w, k in trace),
        probes,
    )


def export(summary):
    start = 411323
    count = 256
    result = {}
    ms = costs(summary)
    for group in (
        "even",
        "jitter",
        "iid",
        "spread",
        "runs3",
        "runs8",
        "burst",
        "mixed",
    ):
        samples = []
        for seed in range(start, start + count):
            mask = make(group, seed)
            if group == "even":
                mask = set(sorted(mask)[:51])
            samples.append(
                [run(mask, p, ms) for p in (Controller(), Near(0), Near(1), Escape())]
            )
        by = {}
        for j, rule in enumerate(("none", "same", "within_one", "original")):
            elapsed = sum(row[j][0] for row in samples)
            proposed = sum(row[j][2] for row in samples)
            by[rule] = {
                "tok_per_s": round(512000 * count / elapsed, 3),
                "tok_per_s_at_2ms_per_guess": round(
                    512000 * count / (elapsed + 2 * proposed), 3
                ),
                "total_proposals": proposed,
                "probes": sum(row[j][3] for row in samples),
                "quicker_than_no_probe": sum(
                    row[j][0] < row[0][0] - 1e-8 for row in samples
                ),
                "slower_than_no_probe": sum(
                    row[j][0] > row[0][0] + 1e-8 for row in samples
                ),
            }
        result[group] = by
    # Also check every alignment for nearby deterministic periods.
    periodic = {}
    for step in range(8, 15):
        masks = [
            set(range(i, step * (512 // step) + 1, step)) for i in range(1, step + 1)
        ]
        assert all(len(m) == 512 // step for m in masks)
        for mask in masks:
            assert schedule(513, mask, Near(4)) == schedule(513, mask, Escape())
        periodic[str(step)] = {
            rule: [len(schedule(513, m, klass())) for m in masks]
            for rule, klass in (
                ("none", Controller),
                ("same", Near),
                ("original", Escape),
            )
        }
    return {
        "start_seed": start,
        "samples_per_family": count,
        "simulated": result,
        "rounds_by_period_and_offset": periodic,
    }


if __name__ == "__main__":
    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).with_name("summary.json")
    )
    print(json.dumps(export(json.loads(path.read_text())), indent=2))
