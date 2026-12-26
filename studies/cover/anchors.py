"""Generate training or development mappings, never deployment evidence.

Each implementation must pass ABC equivalence against the same unoptimized
specification and receive measured area and timing. Preserve unsuccessful
rows for denominator accounting. No external evaluation input is eligible.
"""
from cohorts import render, sha
from registry import read
from actions import (check, cpu, digest, FORGE, HERE, LIB_HASH, Path, json, sqlite3,
                     zlib, np, Network, UNIT)
from hardware import extract, interface
from audit import (aig, setup, frontend, implement, check_protected, all_defined,
                   unrestricted, MAPS)
from multiple import choices
from splice import join, dependence
from lessons import persist, arrays
from cost import Schedule
import argparse
import tempfile
import time
import resource
import collections
import subprocess


BASIC=('abc','choices','twice')


def generated(parents,registry,fold):
    check(fold in ('train','selection','unseen'),'unknown group')
    for item in read(registry,parents):
        if item['fold']!=fold or 'duplicate_of' in item:continue
        source=render(item['kind'],item['number'])
        check(sha(source)==item['source'],'incorrect source')
        yield item['index'],item['kind'],item['structure'],'top',source


def legacy(paths):
    signatures={r['name']:r['src'] for r in map(json.loads,open(FORGE/'agent/results.jsonl'))
                if r.get('variant')=='base'}
    files={}
    for path in paths:
        for src in sorted(path.glob('*.v')):
            if signatures.get(src.stem)==digest(src):files[src.stem]=src
    check(files,'no registered inputs')
    for i,key in enumerate(sorted(files)):
        raw=files[key].read_bytes()
        yield i,key,sha(raw),key,raw


def anchors(d,source,top,benchmark,methods):
    setup(d)
    (d/'spec.v').write_bytes(unrestricted(source) if benchmark else source)
    ports=frontend(d,'spec',top)
    check_protected(d,'spec',top,ports,benchmark)
    all_defined(d,'spec',top,ports)
    aig(d,'spec',top)
    records={}
    networks={}
    for method in methods:
        try:
            (d/'original.v').write_bytes(source)
            info=implement(d,'original',top,method)
            check(info['cec'],'missing check')
            records[method]=info
            if method in BASIC:
                mod=json.loads((d/'original_mapped.json').read_text())['modules'][top]
                net=extract(mod,ports)
                networks[method]=Network(net)
                check(abs(networks[method].source*UNIT/1000-info['area'])<1.e-5,'input area')
        except Exception as e:
            records[method]=dict(failed=reason(e))
    return ports,records,networks


def reason(exc):
    if isinstance(exc,subprocess.TimeoutExpired):return 'timeout'
    msg=str(exc)
    if any(x in msg for x in ['/',chr(92),'\n']):return type(exc).__name__
    return (type(exc).__name__+' '+msg)[:120]


def combine(networks,seed,walks):
    a,merges=join([networks[k] for k in BASIC])
    check(a.count<=500000 and a.n<=65000,'excessive graph')
    s=Schedule(a)
    greedy,flow,best,stats=choices(s,seed,walks)
    value,hist,mixed=dependence(a,best)
    check(value==stats['teacher'],'program mismatch')
    stats.update(merges=merges,classes=a.n,actions=a.count,mixed=bool(mixed))
    data=arrays(seed=s.seed,greedy=greedy,flow=flow,goal=best,offset=s.offset,ops=s.ops,
                out=s.out,anchors=np.asarray(a.anchors,dtype=np.int32),
                gate=np.asarray([m.gate for ops in a.choices for m in ops],dtype='S16'))
    return data,stats


def files():
    return {k:digest(HERE/k) for k in ['actions.py','lessons.py','cost.py','reprice.cpp','multiple.py','splice.py']}


def version():
    return {k:digest(HERE/k) for k in ['cohorts.py','hardware.py','registry.py','anchors.py']}


def run(a):
    t=cpu()
    start=time.monotonic()
    check(0<=a.shard<a.shards and a.walks>=0,'invalid shard')
    benchmark=bool(a.legacy)
    if benchmark:
        check(a.fold=='development' and not a.parents and not a.registry,'keep external sources separate')
        items=list(legacy(a.legacy))
        signature=sha(json.dumps([(k,sha(src)) for _,_,_,k,src in items]).encode())
        methods=list(MAPS)
    else:
        check(a.parents and a.registry,'supply generated parent registry')
        items=list(generated(a.parents,a.registry,a.fold))
        signature=digest(a.registry)
        methods=list(BASIC)
    config=dict(source='legacy-development' if benchmark else 'core-logic',registry=signature,
                family=a.fold,library=LIB_HASH,methods=methods,walks=a.walks,seed=a.seed,
                algorithm=files(),mapper=version(),parents=len(items),
                tools={k:digest(FORGE/k) for k in ('audit.py','agent/graph.py','credit/ledger.py','choice/unify.py')})
    db=persist(a.output,config)
    totals=collections.Counter()
    for j,(key,kind,sig,top,source) in enumerate(items):
        if j%a.shards!=a.shard:continue
        root=sha(source)
        stored=db.execute('select root,measures from derived where seed=?',(key,)).fetchone()
        if stored:
            check(stored[0]==root,'root mismatch')
            stats=json.loads(stored[1])
        else:
            tic=cpu()
            stats=dict(top=top,eligible=False)
            blob=None
            try:
                with tempfile.TemporaryDirectory() as td:
                    ports,scores,nets=anchors(Path(td)/'design',source,top,benchmark,methods)
                stats.update(mapping=scores,ports=ports,gen_cpu=cpu()-tic)
                check(all(k in nets for k in BASIC),'missing input')
                blob,report=combine(nets,a.seed+key,a.walks)
                stats.update(report,eligible=True)
            except Exception as exc:
                stats['error']=reason(exc)
            fold=a.fold if stats['eligible'] else 'failed'
            db.execute('insert into derived values (?,?,?,?,?,?,?,?)',
                       (key,root,sig,fold,kind,json.dumps(stats),cpu()-tic,blob))
            db.commit()
        totals.update(count=1,valid=int(stats['eligible']),actions=stats.get('actions',0))
        if benchmark or totals['count']<=4 or not stats['eligible'] or totals['count']%20==0:
            detail=[(v['area'],round(v['slack'],3)) if 'area' in v else v['failed']
                    for v in stats.get('mapping',{}).values()]
            print(key,kind,stats.get('error','ok'),detail,stats.get('flow'),stats.get('teacher'),
                  dict(totals),round(cpu()-t,1),flush=True)
    db.close()
    print(json.dumps(dict(summary=totals,cpu=cpu()-t,wall=time.monotonic()-start,gpu_seconds=0,
                     peak_kib=max(resource.getrusage(k).ru_maxrss for k in (0,-1)))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--parents',type=Path)
    p.add_argument('--registry',type=Path)
    p.add_argument('--fold',choices=('train','selection','unseen','development'),default='train')
    p.add_argument('--legacy',nargs='+',type=Path)
    for k,v in dict(shards=1,shard=0,seed=25191,walks=24).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
