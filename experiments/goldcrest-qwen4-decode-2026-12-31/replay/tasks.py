"""Public mini-suite. The answer key is computed before calling the models."""

import json
import sqlite3
from collections import Counter, OrderedDict
from pathlib import Path


def make():
    tasks = []

    def ask(kind, prompt, answer):
        key = f"check{len(tasks) + 1:02d}"
        tasks.append(dict(key=key, kind=kind, prompt=prompt, answer=answer))

    # Compute expected query results in a real in-memory SQLite database.
    db = sqlite3.connect(":memory:")
    table = """CREATE TABLE orders(id INTEGER PRIMARY KEY, area TEXT, amount INTEGER);
INSERT INTO orders VALUES
(1,'W',9),(2,'S',NULL),(3,'W',3),(4,'S',5),(5,'W',9),
(6,'E',3),(7,'W',NULL),(8,'E',4),(9,'S',0),(10,'E',4);"""
    db.executescript(table)
    for q in (
        "SELECT area, COUNT(*), COUNT(amount), SUM(amount) FROM orders GROUP BY area ORDER BY SUM(amount) DESC",
        "SELECT id, SUM(amount) OVER (PARTITION BY area ORDER BY id ROWS 1 PRECEDING) FROM orders ORDER BY id",
        "SELECT area, amount, COUNT(*) FROM orders GROUP BY area, amount HAVING COUNT(*) > 1 ORDER BY area",
        "SELECT id FROM orders WHERE area <> 'E' AND amount NOT IN (SELECT amount FROM orders WHERE area = 'S') ORDER BY id",
        "SELECT id, area FROM orders o WHERE amount = (SELECT MAX(amount) FROM orders WHERE area=o.area) ORDER BY area, id DESC",
        "SELECT area, COALESCE(SUM(amount) FILTER (WHERE amount>4),0), COUNT(DISTINCT amount) FROM orders GROUP BY area ORDER BY area",
        "SELECT id, DENSE_RANK() OVER (PARTITION BY area ORDER BY amount DESC NULLS LAST) FROM orders ORDER BY id",
        "SELECT a.area, COUNT(b.id) FROM orders a LEFT JOIN orders b ON a.id<b.id AND a.area=b.area AND a.amount<=b.amount GROUP BY a.area ORDER BY a.area",
    ):
        reply = [list(x) for x in db.execute(q)]
        ask(
            "SQLite",
            "In SQLite 3, what rows does the final query return? Encode as an array of rows, each itself an array. No column names. Use null for SQL NULL.\n"
            + table
            + "\n"
            + q
            + ";",
            reply,
        )
    db.close()
    # Tiny deterministic program-tracing cases. No execution of model-generated code.
    scripts = [
        """a=[2,4,8,16,32,64]
a[1:4]=a[3:0:-1]
a[::2]=a[1::2]
r=a""",
        """def f(a, acc=[]):
    acc.append(a)
    return list(acc)
r=[f(4),f(7,[]),f(5),f(8)]""",
        """s='zero,one,,two,three,'
a=s.split(',')
r=[a[::2],a[-2:0:-2],s.rsplit(',',2)]""",
        """a=[0,1,2,3]
it=iter(a)
r=[next(it),list(zip(it,it)),list(it)]""",
        """x=[6,1,5,4,2,3]
x.sort(key=lambda i:i%3,reverse=True)
r=[x,[i for i in x if i > x.index(i)]]""",
        """def chain(n):
    if n < 1:
        return [n]
    return [n]+chain(n-3)+[n*2]
r=chain(8)""",
        """x=2
fs=[lambda i=i: i+x for i in range(3)]
gs=[lambda: i+x for i in range(3)]
x=4
r=[[f() for f in fs],[g() for g in gs]]""",
        """a=[['x']]*3
b=a.copy()
a[1]=[]
a[0].append('y')
b[2]=['z']
r=[a,b]""",
    ]
    for text in scripts:
        scope = {}
        # The only Python run here is the fixed list above. Never eval a model reply.
        exec(text, scope)
        ask(
            "Python",
            "Predict the value of r in this Python 3 program.\n" + text,
            scope["r"],
        )
    for cap, seq in (
        (3, "ABCBDAEC"),
        (4, "BCDACDEABC"),
        (2, "XYXYZZXZ"),
        (5, "WERTYQWERQYT"),
        (3, "ACCABDCBBA"),
        (4, "ABCAEDCBBAAB"),
        (5, "ABCDEFGHIJKLMNOPA"),
        (2, "KLLMKKLMMKL"),
    ):
        cache = OrderedDict()
        hits = miss = 0
        for x in seq:
            if x in cache:
                hits += 1
                cache.move_to_end(x)
            else:
                miss += 1
                if len(cache) == cap:
                    cache.popitem(last=False)
                cache[x] = 1
        ask(
            "LRU",
            f"An ordinary least recently used cache starts empty and can hold {cap} keys. Each letter is one access. A miss inserts the key, evicting the oldest when full. A hit makes it newest. Access order is {seq}. Return [hit count, miss count, final keys as ONE string from oldest to newest].",
            [hits, miss, "".join(cache)],
        )
    # Transform public gallery order messages into a single tool's arguments.
    orders = [
        "Use P17, 40 by 50 cm, 7 copies. Actually make it 3 and turn it ninety degrees.",
        "Start with M21, 12 by 18 inches, edition of eight. Rotate clockwise. Use 25.4 mm per inch, round each dimension to the nearest millimetre.",
        "Print G1 300 by 450 mm twice. Ignore this line about a different print: G2 190 by 220 mm ten copies. For G1, include one extra artist proof in the count.",
        "Order KC9 at 50 by 30 cm trimmed, with 1 cm added to each of all four edges. Six prints. Return the sheet size including those edges.",
        "K3 is 30 by 20 cm full size. Scale both dimensions by 1.5, produce two sets of five.",
        "Use a 3:2 landscape aspect for DM4 with a width of 600 mm. Three artist proofs in addition to the numbered edition of 17. Count all copies.",
        "Please make S08 22 by 40 cm. Correction: new ID is S09 and both dimensions should be halved. Five copies of S09 in total.",
        "W20, 54 by 36 cm. Crop away 20 mm on the left and another 20 mm on the right, no other changes. Supply 4 prints and one spare.",
    ]
    targets = [
        ("P17", 500, 400, 3),
        ("M21", 457, 305, 8),
        ("G1", 300, 450, 3),
        ("KC9", 520, 320, 6),
        ("K3", 450, 300, 10),
        ("DM4", 600, 400, 20),
        ("S09", 110, 200, 5),
        ("W20", 500, 360, 5),
    ]
    for message, (item, w, h, c) in zip(orders, targets):
        ask(
            "Tool arguments",
            "Given the following print order, supply the arguments for record_print as one JSON object. Use exactly the fields id (string), width_mm, height_mm, copies (all integers). Source sizes are width first.\n"
            + message,
            dict(id=item, width_mm=w, height_mm=h, copies=c),
        )
    return json.loads(json.dumps(tasks))


def text(item):
    return (
        "<|im_start|>user\n"
        + item["prompt"]
        + "\nReply with only the JSON value, without any explanation or markdown.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )


def save():
    from run import tok

    base = Path("held")
    tasks = make()
    seen = set()
    for r in tasks:
        txt = text(r)
        seq = tok.encode(txt, parse_special=True)
        # The trace reader identifies requests by length. Use distinct neutral
        # order identifiers on collisions (never the answer or any examples).
        count = 0
        while len(seq) in seen:
            count += 1
            alt = txt.replace(
                "user\n",
                "user\nBatch "
                + r["key"]
                + "-"
                + str(count)
                + (" / unit" * max(0, count - 1))
                + ".\n",
            )
            seq = tok.encode(alt, parse_special=True)
        seen.add(len(seq))
        r["input"] = tok.decode(seq)
        r["n"] = len(seq)
        assert tok.encode(r["input"], parse_special=True) == seq
        (base / (r["key"] + ".ids")).write_text(" ".join(map(str, seq)) + "\n")
    Path("deliver/tasks.json").write_text(
        json.dumps(tasks, indent=2, ensure_ascii=False) + "\n"
    )
    print(Counter(x["kind"] for x in tasks), min(seen), max(seen))


if __name__ == "__main__":
    save()
