"""Recompute the main comparisons offline with Python 3. No model or GPU required."""
from pathlib import Path
import csv, json, hashlib, re, statistics
ROOT = Path(__file__).resolve().parent
def read(n):
    return json.loads((ROOT/n).read_text())
def require(b, label):
    if not b:
        raise ValueError(label)
def digest(b):
    return hashlib.sha256(b).hexdigest()
for line in (ROOT/'SHA256SUMS').read_text().splitlines():
    sha, fn = line.split('  ',1)
    require(sha == digest((ROOT/fn).read_bytes()), fn)
data=read('outputs.json')
totals=read('totals.json')
names=[c['run'] for c in read('runs.json')]
require(len(names)==9 and set(names)==set(data), 'runs')
with (ROOT/'cases.csv').open(newline='') as fh:
    metrics=list(csv.DictReader(fh))
require(len(metrics)==75, '75 cases')
keyed={(m['run'],m['case']):m for m in metrics}
require(len(keyed)==len(metrics), 'duplicate case')
for (run,case),r in keyed.items():
    record=data[run][case]
    ts=record['tokens']
    info=record['engine_done'].split()
    require(digest(str(ts).encode())[:10]==r['output_token_sha256_10'], (run,case,'token digest'))
    require(len(ts)==int(r['generated_tokens'])==int(info[1]),(run,case,'reply length'))
    require(int(r['read_tokens'])+int(r['reused_tokens'])==int(r['input_tokens'])==int(info[2]),(run,case,'prompt accounting'))
    require(float(info[3])==float(r['pp_ms']) and float(info[4])==float(r['gen_ms']),(run,case,'time'))
    require('experts_streamed=0' in info,(run,case,'expert cache'))
    if case.startswith(('cold','schema_')):
        require(int(r['reused_tokens'])==0,(run,case,'cold'))
raw=read('cases.json')
extra=read('long.json')
tail=read('setup.json')['follow_up_tail']
require(digest((ROOT/'cases.json').read_bytes())=='617b09255ea12ffed58e653b1beb54d10f608ac5cc45b9f604f5cd40ed75f3df','original fixture')
sql=next(ids for k,ids,limit in raw if k=='cold2')
for k,ids,limit in extra:
    if k.startswith('schema_'):
        require(ids[:3]==sql[:3] and ids[5:]==sql[5:] and len(ids)==len(sql)==4096, (k,'different rows'))
        require((k=='schema_JADE')==(ids==sql), (k,'label'))
for run,cases in data.items():
    expected={k:(ids,limit) for k,ids,limit in (extra if run.startswith('long') else raw)}
    previous=[]
    for name,r in cases.items():
        ids,limit=expected[name]
        if ids is None:
            ids=previous+tail
        previous=ids+r['tokens']
        require(len(ids)==int(keyed[run,name]['input_tokens']) and len(r['tokens'])<=limit, (run,name,'fixture length'))
        val={'smoke':'1141','branch':'531','warm0':'82047','warm3':'82050'}.get(name)
        if name.startswith('edge'):
            val=str(10000+int(name[4:]))
        body=r['text'].replace('<|im_end|>','').strip()
        if val is not None:
            require((body==val)==(keyed[run,name]['fixed_answer_ok']=='True'),(run,name,'fixed answer score'))
        if run.startswith('long') and name=='cold3':
            require(json.loads(body)==['RED-7281','BLUE-4137','GREEN-6954'], (run,name,'ordered extraction'))
for x,y in [('trialA1','trialA2'),('trialB1','trialB2'),('verify2','fuse1')]:
    for case in data[x]:
        require(data[x][case]['tokens']==data[y][case]['tokens'],(x,y,case,'repeatability'))
        require(keyed[x,case]['first_scores_sha256']==keyed[y,case]['first_scores_sha256'],(x,y,case,'score hash'))
    print(x,y,sum(len(r['tokens']) for r in data[x].values()),'identical generated IDs')
for label, cases in [('4k',('cold0','cold1','cold2')),('16k',('cold3',)),('64k',('cold3',))]:
    pair=[]
    for group,profile in [('A','control'),('B','fusion')]:
        runs=['long'+group] if label=='64k' else ['trial'+group+t for t in ('1','2')]
        rows=[keyed[n,c] for n in runs for c in cases]
        tps=1000*sum(int(r['read_tokens']) for r in rows)/sum(float(r['pp_ms']) for r in rows)
        pair.append(tps)
        require(abs(tps-totals[label][profile]['pp_tps'])<.001,(group,label,'prefill'))
        avg=statistics.mean(float(r['wall_s']) for r in rows)
        require(abs(avg-totals[label][profile]['wall_s'])<.00001,(group,label,'wall'))
    print(label,'%.1f to %.1f tok/s (%+.2f%%)'%(pair[0],pair[1],100*(pair[1]/pair[0]-1)))
for q in ('baseA','fuse1'):
    line,=[v for v in read('profiles.json')[q] if 'timing: 16377 tokens' in v]
    seconds=re.search(r'hc read: inject (\d+)',line).group(1)
    print(q,seconds,'ms in separate injection stage')
for mode in ('A','B'):
    n='long'+mode
    print(n, 'fixed checks',sum(r['fixed_answer_ok']=='True' for (t,c),r in keyed.items() if t==n))
    for k,r in data[n].items():
        if k.startswith('schema_'):
            print(k,'SQL started', bool(re.search(r'CREATE\s+TABLE',r['text'],re.I)),r['text'].strip()[:50])
print('All counters verified. Read the text in outputs.json for the behaviour check.')
