"""One wide check after two clean/partial cycles at width seven.

Keep the payout of the probe, the opportunity cost of a probe and the end-to-end
effect of an enabled controller separate. On paired simulations the alternatives
must emit the same number of tokens, at exactly the same error positions.
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from guard import Controller, Escape, schedule
from prediction import costs, make
from stats import counted, load, rate


def events(tr):
    control = Escape()
    idx = 1
    for t, k in tr:
        assert t == control.width
        if control.probe:
            assert t == 16
            yield idx, k
        idx += 1 + k
        control.accept(k)
    assert idx == 513


def matched_fork(at, bad, ms):
    """Same remaining length. One probe now or no probe. No more probes in either arm."""
    shifted = {x - at + 1 for x in bad if x >= at}
    duration = []
    for first in (7, 16):
        policy = Controller()
        # Immediately after a partial seven. The previous window was neither clean nor empty.
        policy.width = first
        trace = schedule(514 - at, shifted, policy)
        assert sum(a + 1 for w, a in trace) == 513 - at
        duration.append(sum(ms[w] for w, a in trace))
    return duration[0] - duration[1]


def study(s):
    ms = costs(s)
    start = 309107
    n = 256
    result = {}
    for kind in ("even", "jitter", "iid", "spread", "runs3", "runs8", "burst", "mixed"):
        counters = Counter()
        before = after = 0.0
        for seed in range(start, start + n):
            wrong = make(kind, seed)
            if kind == "even":
                # Clamp to 51 errors like the hardware trials.
                wrong = set(sorted(wrong)[:51])
            off = schedule(513, wrong)
            on = schedule(513, wrong, Escape())
            a = sum(ms[t] for t, k in off)
            b = sum(ms[t] for t, k in on)
            before += a
            after += b
            counters[
                "faster" if a - b > 1e-8 else "slower" if a - b < -1e-8 else "tied"
            ] += 1
            counters["probe_trials"] += int(off != on)
            for pos, match in events(on):
                if pos + 15 > 512:
                    counters["tail"] += 1
                    continue
                counters["tried"] += 1
                counters["paid"] += int(match >= 8)
                counters["empty"] += int(match == 0)
                reward = matched_fork(pos, wrong, ms)
                counters[
                    "wins" if reward > 1e-8 else "losses" if reward < -1e-8 else "equal"
                ] += 1
                counters["paid_losses"] += int(match >= 8 and reward < -1e-8)
                counters["unpaid_wins"] += int(match < 8 and reward > 1e-8)
        out = {
            k: counters[k]
            for k in [
                "probe_trials",
                "faster",
                "slower",
                "tied",
                "tried",
                "tail",
                "paid",
                "empty",
                "wins",
                "losses",
                "equal",
                "paid_losses",
                "unpaid_wins",
            ]
        }
        out.update(
            off_tps=round(512000 * n / before, 3), on_tps=round(512000 * n / after, 3)
        )
        assert out["faster"] + out["slower"] + out["tied"] == n
        assert out["wins"] + out["losses"] + out["equal"] == out["tried"]
        result[kind] = out
    return {"seed": [start, start + n - 1], "masks": n, "results": result}


def cost(a, b):
    """Marginal costs a real drafter has to beat. Each candidate is charged, even after an earlier miss."""
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x["token_sha256"] == y["token_sha256"]
        assert x["prompt_sha256"] == y["prompt_sha256"]
        assert x["mutations"] == y["mutations"]
    before, after = rate(a), rate(b)
    extra = sum(
        y["controller"]["offered"] - x["controller"]["offered"] for x, y in zip(a, b)
    )
    fewer = before["rounds"] - after["rounds"]
    saved = before["ms"] - after["ms"]
    return {
        "saved_verification_ms": saved,
        "fewer_rounds": fewer,
        "extra_proposals": extra,
        "max_mean_verification_ms": before["ms"] / after["rounds"],
        "mean_verification_ms": after["mean"],
        "max_ms_per_extra_proposal_at_zero_fixed_cost": saved / extra
        if extra > 0
        else None,
        "net_saved_ms_if_2ms_per_guess": saved - 2 * extra,
        "net_saved_ms_if_4ms_per_round": saved + 4 * fewer,
        "net_saved_ms_if_4ms_per_guess": saved - 4 * extra,
        "percent_less_time": 100 * saved / before["ms"],
        "percent_more_tokens_per_s": 100 * saved / after["ms"],
        "before_disagreements": sum(x["off_path"] for x in a),
        "after_disagreements": sum(x["off_path"] for x in b),
    }


def hardware(data):
    cases = []
    all_before = []
    all_after = []
    for i in range(1, 11):
        a, b = [data[f"code-phase-{tag}-{i}"] for tag in ("guard", "escape")]
        assert a["mutations"] == b["mutations"] == [i + 10 * j for j in range(51)]
        assert (
            a["token_sha256"] == b["token_sha256"] and a["tokens"] == b["tokens"] == 513
        )
        assert a["follow"] and b["follow"] and a["adaptive"] and b["adaptive"]

        def trace(r):
            return [(w, y - 1) for w, k, s, x, y in counted(r)]

        # A clipped terminal free proposal may include rows the caller cannot receive.
        observed = list(events(trace(b)))
        if i >= 9:
            assert trace(a) == trace(b) and not observed
        all_before.append(a)
        all_after.append(b)
        cases.append(
            {
                "start": i,
                "probes": observed,
                "guard": rate([a]),
                "probe_cost": cost([a], [b]),
                "escape": rate([b]),
                "guard_argmax_diff": a["off_path"],
                "escape_argmax_diff": b["off_path"],
            }
        )
    for row in cases:
        assert len(row["probes"]) == int(row["start"] <= 8)
        if row["probes"]:
            assert row["probes"][0][1] == 9
    shifted = {}
    shifted_runs = {}
    for tag in ("7", "10", "guard", "escape", "16"):
        rs = [data[c + "-shift-" + tag] for c in ("code", "tools", "reason", "chat")]
        assert all(r["seed"] == 419001 + i for i, r in enumerate(rs))
        assert all(
            r["mutations"] == data[r["case"] + "-shift-guard"]["mutations"] for r in rs
        )
        shifted_runs[tag] = rs
        shifted[tag] = {
            "rates": rate(rs),
            "probes": [list(events(trace(r))) for r in rs] if tag == "escape" else None,
        }
    return {
        "shifted": shifted,
        "probe_cost_all": cost(all_before, all_after),
        "probe_cost_stuck": cost(all_before[:8], all_after[:8]),
        "probe_cost_shifted": cost(shifted_runs["guard"], shifted_runs["escape"]),
        "phases": cases,
        "all_guard": rate(all_before),
        "all_escape": rate(all_after),
        "stuck_guard": rate(all_before[:8]),
        "stuck_escape": rate(all_after[:8]),
    }


def export(s, data):
    def consistent(x):
        if isinstance(x, float):
            return round(x, 5)
        if isinstance(x, (list, tuple)):
            return [consistent(i) for i in x]
        if isinstance(x, dict):
            return {k: consistent(v) for k, v in x.items()}
        return x

    return {"simulated": study(s), "measured": consistent(hardware(data))}


if __name__ == "__main__":
    s = json.loads(
        (
            Path(sys.argv[1])
            if len(sys.argv) > 1
            else Path(__file__).with_name("summary.json")
        ).read_text()
    )
    out = (
        {"simulated": study(s)}
        if len(sys.argv) > 1
        else export(s, load(Path(__file__).with_name("rounds.jsonl")))
    )
    print(json.dumps(out, indent=2))
