import statistics as st, collections as C, json, sys

data = C.defaultdict(list)
opt = json.load(open("qbench.json"))
for l in open("runs/att1/output"):
    tag, w, n, r, *times = l.split()
    if tag != "PASS":
        print(l)
        continue
    data[(int(w), int(n))].extend(map(float, times))
order = {
    k: [st.median(data[(w, k)]) for w in range(1, 9)]
    for k in range(len(opt))
    if all((w, k) in data for w in range(1, 9))
}


def show(k):
    print("%3d" % k, " ".join(map(str, opt[k])), round(sum(order[k]) / 8, 3), *[round(y, 1) for y in order[k]])


show(0)
for k in sorted(order, key=lambda k: sum(order[k]))[:6]:
    show(k)
