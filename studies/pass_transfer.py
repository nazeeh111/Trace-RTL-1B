"""Post hoc factorial check on synthetic tuning roots, with no optimizer credit.

Eight-pass synthesis, primary panel and model training never read these
diagnostics. Restrict the vocabulary to the two observed architecture
choices and the specific pass suffix in the constrained-agent study.
"""
from pathlib import Path
import argparse
import hashlib
import json
import resource
import sqlite3
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'forge'/'evaluation'))
from proof import inspect_source, reason, LIB_SHA, CONTRACT, cpu, digest
from lock import verify
import audit
from flow import setup
from synthetic import Task
sys.path.append(str(ROOT/'forge'/'opponent'))
from verbs import emit

PROGRAMS={'plain':'share skip','planes':'planes skip',
          'passes':'share rewriteall resub fraig dch skip',
          'both':'planes rewriteall resub fraig dch skip'}


def measure(d,program,module):
    current=cpu()
    try:
        t=cpu()
        body=emit(module,'top',program)
        generate=cpu()-t
        m,canonical=inspect_source(body,'top',d/'candidate-front',False)
        def ports(mod):
            return [(k,p['direction'],len(p['bits']),p.get('signed',0),p.get('offset',0),p.get('upto',0))
                    for k,p in mod['ports'].items()]
        if canonical or ports(module)!=ports(m):raise ValueError('interface')
        (d/'candidate.v').write_bytes(body)
        audit.all_defined(d,'candidate','top',ports(m))
        audit.source_sat(d,'top')
        point=audit.implement(d,'candidate','top')
        return dict(verified=True,sat=True,cec=point['cec'],area=point['area'],slack=point['slack'],
                    met=point['met'],source=digest(body),mapped=point['sha'],
                    proposal_cpu=generate,cpu=cpu()-current)
    except Exception as exc:return dict(verified=False,cpu=cpu()-current,reason=reason(exc))


def one(seed,root):
    body=Task(seed).render(0).encode()
    if digest(body)!=root:raise ValueError('wrong source')
    start=cpu()
    record=dict(seed=seed,root=root,programs={})
    try:
        with tempfile.TemporaryDirectory() as home:
            d=Path(home)
            mod,_=inspect_source(body,'top',d/'front',False)
            ports=audit.frontend(d/'front','spec','top')
            audit.all_defined(d/'front','spec','top',ports)
            for name,prog in PROGRAMS.items():
                q=d/name
                setup(q)
                (q/'spec.v').write_bytes(body)
                audit.aig(q,'spec','top')
                record['programs'][name]=measure(q,prog,mod)
    except Exception as e:record['error']=reason(e)
    record['cpu']=cpu()-start
    return record


def run(a):
    t=cpu()
    start=time.monotonic()
    pinned=verify()['identity']
    config=dict(frozen=pinned,library=LIB_SHA,contract=CONTRACT,programs=PROGRAMS,code=digest(Path(__file__).read_bytes()))
    with sqlite3.connect(a.data.resolve().as_uri()+'?mode=ro',uri=True) as db:
        rows=[(i,h) for i,h in db.execute("select seed,root from derived where fold='train' order by seed")
              if int(hashlib.sha256(h.encode()).hexdigest()[:6],16)%8==1]
    if len(rows)!=94:raise ValueError('expected 94 tuning roots')
    a.out.mkdir(parents=True,exist_ok=True)
    records=[]
    for i,h in rows:
        file=a.out/f'{i}.json'
        if not file.is_file():
            record=dict(one(i,h),config=config)
            stage=file.with_suffix('.stage')
            stage.write_text(json.dumps(record,sort_keys=True)+'\n')
            stage.replace(file)
        record=json.loads(file.read_bytes())
        if record['config']!=config or record['root']!=h:raise ValueError('checkpoint mismatch')
        records.append(record)
        if len(records)%5==1:
            print(len(records),record.get('error','ok'),[v.get('area',v.get('reason')) for v in record['programs'].values()],
                  round(cpu()-t,2),flush=True)
    summary=dict(config=config,cases=len(records),cpu=sum(r['cpu'] for r in records),
                 invocation_cpu=cpu()-t,invocation_wall=time.monotonic()-start,
                 peak_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0,pairs={})
    for x,y in [('plain','planes'),('passes','both'),('plain','passes'),('planes','both')]:
        paired=[(r['programs'][x]['area'],r['programs'][y]['area']) for r in records
                if all(r['programs'].get(k,{}).get('met') for k in (x,y))]
        summary['pairs'][x+' to '+y]=dict(count=len(paired),reference=sum(u for u,v in paired),
             candidate=sum(v for u,v in paired),win=sum(v<u for u,v in paired),lose=sum(v>u for u,v in paired))
    (a.out/'results.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')
    print(summary['pairs'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    run(p.parse_args())
