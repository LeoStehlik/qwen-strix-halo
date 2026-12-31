#!/usr/bin/env python3
"""Replay Goldcrest's policy on recorded proposals and audit the client timing intervals."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
COST = (0, 21.8, 25.6, 28.5, 31.0, 33.1, 35.9, 37.5, 40.8)
TREE_HASH = "8b21a5ba591cd4115034fff8837a666d8024fe095c3f8e1d1492ef514e230118"
GRID_HASH = "6cfabfe6fb9d94fa52269a63d58d75b2be76775d72ead7be4204643b1dc03e82"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def lines(name):
    return [json.loads(x) for x in (STUDY / (name + ".jsonl")).read_text().splitlines()]


def read_trees():
    raw = (HERE / "trees.tsv").read_bytes()
    require(sha256(raw).hexdigest() == TREE_HASH, "tree checksum")
    diagnostic = json.loads((STUDY / "measurements/windows/positions.json").read_text())
    trees = defaultdict(list)
    for line in raw.decode("ascii").splitlines():
        case, pos, width, count, *rest = line.split("\t")
        require(len(rest) == 21, "incomplete proposal")
        require(int(pos) == diagnostic["P"][case]["inputs"] + len(trees[case]), "position")
        depths, probs, matches, used = [0], [1.0], [1], set()
        for i in range(0, 21, 3):
            parent, reach, hit = int(rest[i]), float(rest[i + 1]), int(rest[i + 2])
            require(0 <= parent < len(depths) and 0 < reach <= min(1.0, probs[parent] + 1e-5), "proposal")
            require(hit in (0, 1) and (not hit or (matches[parent] and parent not in used)), "path label")
            if hit:
                used.add(parent)
            matches.append(hit)
            probs.append(reach)
            depths.append(1 + depths[parent])
        trees[case].append((int(width), int(count), depths, probs, matches))
    require(len(trees) == 10 and sum(map(len, trees.values())) == 5114, "task count")
    visits = clipped = 0
    for case, tree in trees.items():
        p, b = (diagnostic[k][case] for k in ("P", "B"))
        require(all(p[k] == b[k] for k in ("case", "inputs", "prompt", "output_tokens", "token_hash")), "task")
        require(len(tree) == p["rounds"] == p["rows"] == b["output_tokens"] - 1, "full coverage")
        at, widths = 0, Counter()
        for i, (w, advance, _, _, hits) in enumerate(tree):
            if i != at:
                require(w == advance == 0, "unexpected historical visit")
                continue
            require(1 <= w <= 8 and advance == min(len(tree) - i, sum(hits[:w])), "historical step")
            clipped += advance < sum(hits[:w])
            visits += 1
            widths[str(w)] += 1
            at += advance
        require(at == len(tree) and widths == b["widths"] and sum(widths.values()) == b["rounds"], "visit counts")
    require((visits, clipped) == (1807, 8), "historical coverage")
    print("5,114 positions, 35,798 candidates, 1,807 historical visits, eight final steps clipped")
    return trees, diagnostic


def choose(depths, probs, rate):
    # The target-match labels are intentionally absent from this function.
    width, best, gain = 1, 0.0, 0.0
    for w in range(2, 9):
        gain += probs[w - 1] ** (1.0 + 0.1 * (depths[w - 1] - 1))
        value = gain - rate * (COST[w] - COST[1])
        if value > best:
            best, width = value, w
    return width


def replay():
    trees, diagnostic = read_trees()
    timings = [r for r in lines("timing") if r["run"] == "measured"]
    rounds = lines("rounds")
    spans = defaultdict(list)
    later = []
    first = []
    walk = []
    gaps = seconds = 0
    for t in timings:
        case = t["case"]
        tree = trees[case]
        source = diagnostic["P"][case]
        require((source["prompt"], source["token_hash"]) == (t["prompt_hash"], t["output_hash"]), "same tokens")
        require(len(t["gaps_ns"]) == len(tree) == 511, "output cap")
        earned, elapsed = 7.0, 88.0
        pos = 0
        while pos < len(tree):
            _, _, depths, probs, hits = tree[pos]
            width = choose(depths, probs, min(.157, max(.048, earned / elapsed)))
            advance = min(sum(hits[:width]), len(tree) - pos)
            index = t["inputs"] + pos
            record = rounds[len(walk)]
            expected = (case, index, width, advance - 1)
            require(expected == tuple(record[k] for k in ("case", "position", "width", "accepted")), "decision")
            require(record["suffix"] == 0, "suffix")
            walk.append("\t".join(map(str, expected)))
            span = t["gaps_ns"][pos:pos + advance]
            spans[width].append((sum(span), advance))
            first.append(span[0])
            later.extend(span[1:])
            earned = .94 * earned + advance
            elapsed = .94 * elapsed + COST[width]
            pos += advance
        gaps += len(t["gaps_ns"])
        seconds += sum(t["gaps_ns"])
    require(len(walk) == len(rounds) == 1186 and sum(k * len(v) for k, v in spans.items()) == 4324, "coverage")
    require((gaps, seconds, len(later)) == (3066, 34001046646, 1880), "total client time")
    require(min(first) > 5_000_000 > max(later), "burst boundaries")
    print("1,186 exact release choices, 4,324 verified rows, 3,066 output intervals")
    print(f"Smallest leading gap {min(first)/1e6:.3f} ms, largest later gap {max(later)/1e6:.3f} ms")
    print(f"All later gaps combined {sum(later)/1e6:.3f} ms")
    print("Width  Calls  Intervals  Median ms  Total s")
    for w, items in sorted(spans.items()):
        durations, counts = zip(*items)
        print(f"{w:5} {len(items):6} {sum(counts):10} {statistics.median(durations)/1e6:10.3f} {sum(durations)/1e9:8.4f}")
    middle = [span for width in range(2, 6) for span in spans[width]]
    print(f"Widths 2 to 5 cover {len(middle)} steps and {100*sum(x for x, _ in middle)/seconds:.2f}% of elapsed time.")
    print(f"Subtracting every later gap gives {gaps * 1e9 / (seconds - sum(later)):.2f} tok/s.")
    for goal in (91, 95, 105):
        saving = seconds / 1e9 - gaps / goal
        print(f"At {goal} tok/s save {saving:.6f} s or {saving * 1000 / len(walk):.3f} ms per unchanged step.")
    return walk


def grid(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == GRID_HASH, "result differs from original sweep")
    rows = {}
    for line in raw.decode("ascii").splitlines():
        fields = line.split()
        param = tuple(map(float, fields[:8]))
        require(len(fields) == 48 and param not in rows, "parameter record")
        # Integer microseconds keep sums and tie breaking independent of accumulation order.
        ms = [round(float(x) * 1000) for x in fields[8::4]]
        steps = sum(map(int, fields[9:32:4]))
        verified = sum(map(int, fields[10:32:4]))
        rows[param] = (sum(ms[:6]), sum(ms[:2] + ms[6:]), sum(ms[2:6]), steps, verified)
    require(len(rows) == 30000, "grid size")
    ref = rows[1, .1, 1, 1, 0, .94, 0, 0]
    best = min(rows.values(), key=lambda row: row[0])
    selected = [min((v for k, v in rows.items() if k[6] == r), key=lambda row: row[1]) for r in (0, 1)]
    require(ref == (33788450, 31332600, 22998650, 1186, 4324), "control")
    require(best == (33582200, 31274600, 22805600, 1163, 4421), "best in hindsight")
    require([v[:3] for v in selected] == [(33905600, 31054200, 23186350), (33749550, 31055800, 23033000)],
            "separate selection")
    print(f"30,000 simulated settings, best in hindsight saves {(ref[0] - best[0])/1e6:.5f} s.")
    for label, item in zip(("Original order", "Reordered"), selected):
        print(f"{label}, change on four longer prompts after separate selection {100*(item[2]/ref[2]-1):+.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walk", type=Path, help="output of sweep --walk")
    parser.add_argument("--grid", type=Path, help="output of sweep")
    args = parser.parse_args()
    measured = replay()
    if args.walk:
        require(args.walk.read_text().splitlines() == measured, "compiled controller")
        print("Compiled controller and recorded decisions agree.")
    if args.grid:
        grid(args.grid)
