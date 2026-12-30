"""Run a single Python patch in a disposable, unprivileged, offline test container."""
import ast, copy, inspect, json, os, sys
if __name__!="__main__" or not os.path.exists('/.dockerenv') or os.getuid()!=65534:
    raise SystemExit("container only")
rec=json.load(sys.stdin)
def canonical(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,sort_keys=True)
def load(code):
    tree=ast.parse(code)
    allowed={'math','collections','itertools','bisect','copy','re','heapq','decimal','functools','statistics','operator','string','datetime','typing','unicodedata','calendar','fractions','dataclasses','numbers','sys'}
    for part in ast.walk(tree):
        if isinstance(part,ast.Import):
            if not all(i.name.split('.')[0] in allowed for i in part.names):raise ValueError()
        if isinstance(part,ast.ImportFrom):
            if part.level or part.module.split('.')[0] not in allowed:raise ValueError()
    ns={}
    exec(compile(tree,'implementation','exec'),ns)
    return ns[rec['name']]
try:
    before=load(rec["original"])
    fn=load(rec['after'])
    assert inspect.signature(fn)==inspect.signature(before)
except BaseException:
    print('INVALID')
    raise SystemExit()
n=0
for case in rec['checks']:
    inp=copy.deepcopy(case['args'])
    try:
        actual=fn(*inp)
        if canonical(actual)==canonical(case['expected']) and canonical(inp)==canonical(case['args']): n+=1
    except BaseException:pass
print(n)
