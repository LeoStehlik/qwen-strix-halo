"""Deterministic controls for the width decisions. No GPU or model required."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from escape import events
from guard import Controller, Escape, orbit, schedule
from policy import cycle
from prediction import QuickExit
from probe import check_widths
from probe_cost import price


def widths(ctl, accepts):
    return [ctl.width] + [ctl.accept(k) for k in accepts]


class Decisions(unittest.TestCase):
    def test_supported_shapes(self):
        check_widths([1, 7, 16], False)
        check_widths([16, 32, 64], True)
        for widths, wide in [
            ([], False),
            ([0], False),
            ([16, 17], False),
            ([65], True),
            ([1, 128, 64], True),
        ]:
            with self.assertRaises(ValueError):
                check_widths(widths, wide)

    def test_payoff(self):
        self.assertEqual(widths(Controller(), [15, 8, 7]), [16, 16, 16, 7])

    def test_no_promotion_on_zero(self):
        self.assertEqual(widths(Escape(), [3, 6, 2, 6, 0, 0]), [16, 7, 7, 7, 7, 7, 2])

    def test_first_guess_failures(self):
        self.assertEqual(widths(Escape(), [0, 0, 0, 1, 6, 6]), [16, 7, 2, 2, 7, 7, 16])
        self.assertEqual(widths(QuickExit(), [0, 0, 1, 6]), [16, 7, 2, 7, 16])

    def test_two_cycles_and_only_one_probe(self):
        for i in range(1, 6):
            observed = widths(Escape(), [1, 6, i, 6, 2, 4, 6, 2])
            self.assertEqual(observed, [16, 7, 7, 7, 7, 16, 7, 7, 7])
        self.assertEqual(widths(Escape(), [0, 6, 2, 6, 2, 8]), [16, 7, 7, 7, 7, 16, 16])

    def test_first_miss_on_probe(self):
        # A failed probe must not repeat until two completely new cycles have passed.
        self.assertEqual(
            widths(Escape(), [1, 6, 1, 6, 3, 0, 0, 1, 6, 5, 6, 1]),
            [16, 7, 7, 7, 7, 16, 7, 2, 7, 7, 7, 7, 16],
        )

    def test_cost_crossover(self):
        r = {"saved_verification_ms": 80.0, "fewer_rounds": 10, "extra_proposals": 30}
        self.assertEqual(price(r, 1, 3), {"saved_ms": 0, "max_ms_per_extra_guess": 3.0})
        self.assertEqual(price(r, 1, 2.5)["saved_ms"], 15.0)
        self.assertEqual(price(r, 1, 3.5)["saved_ms"], -15.0)
        r.update(fewer_rounds=0, extra_proposals=0)
        self.assertEqual(
            price(r, 10, 5), {"saved_ms": 80.0, "max_ms_per_extra_guess": None}
        )

    def test_offsets(self):
        for i in range(1, 11):
            a = orbit(513, i)
            b = orbit(513, i, True)
            self.assertEqual(len(a), 103 if i <= 4 else 102 if i <= 8 else 52)
            self.assertEqual(len(b), 54 if i <= 8 else 52)
            self.assertEqual(list(events(b)), [(i + 21, 9)] if i <= 8 else [])
            self.assertEqual(sum(1 + k for _, k in b), 512)
            sent = cycle(513, i, 0, "phase-escape")
            self.assertEqual(sent[1:] + sent[:1], [w for w, _ in b])

    def test_errors_cannot_change_an_earlier_choice(self):
        for cutoff in (1, 9, 16, 40, 65, 123, 459):
            fixed = set(range(2, cutoff, 10))
            for policy in (Controller, Escape, QuickExit):
                traces = []
                for future in (set(), set(range(cutoff, 513))):
                    idx = 1
                    h = []
                    for w, k in schedule(513, fixed | future, policy()):
                        h.append((idx, w))
                        if idx + w > cutoff:
                            break
                        idx += k + 1
                    traces.append(h)
                self.assertEqual(*traces)


if __name__ == "__main__":
    unittest.main()
