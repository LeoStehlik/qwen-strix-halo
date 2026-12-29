"""Recompute the busy-time intervals in each measured block of 40 layers."""

import json
from collections import Counter
from pathlib import Path


def duration(windows):
    end = total = 0
    for start, stop in sorted(windows):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def compare(data, verbose=True):
    summary = {}
    for run, record in data.items():
        functions = record["symbols"]
        span = record["duration_ns"]
        kernels = []
        work = Counter()
        calls = Counter()
        queues = Counter()
        scoped = []
        memory = Counter()
        for start, width, symbol, q, grid in record["events"]:
            name = functions[symbol]
            if not (0 <= start <= start + width <= span and width > 0):
                raise ValueError(f"{run}: invalid timing")
            if not grid:
                if name != "Barrier":
                    memory[name] += width
                continue
            kernels.append((start, start + width))
            work[name] += width
            calls[name] += 1
            queues[q] += width
            if name in ("RoutedPairQ8F16Kernel", "RoutedDownF16Kernel", "q8_tile"):
                scoped.append((start, start + width))
        busy = duration(kernels)
        pair_time = duration(scoped)
        total = sum(work.values())
        summary[run] = dict(
            span=span,
            dispatches=len(kernels),
            sums=total,
            busy=busy,
            overlap=total - busy,
            no_kernel=span - busy,
            queues=len(queues),
            expert_calls=len(scoped),
            expert_busy=pair_time,
        )
        if verbose:
            print(run)
            for k, v in summary[run].items():
                print("  ", k, v if k in ("dispatches", "queues", "expert_calls") else f"{v / 1e6:.3f} ms")
            print("  queue totals (ms)", {q: round(t / 1e6, 2) for q, t in queues.items()})
            print("  memory (ms)", {m: round(t / 1e6, 2) for m, t in memory.items()})
            for k, v in work.most_common(10):
                print("  ", round(v / 1e6, 2), calls[k], k[:55])
    return summary


if __name__ == "__main__":
    compare(json.loads(Path(__file__).with_name("windows.json").read_text()))
