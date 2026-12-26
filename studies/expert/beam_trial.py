"""Batched complete-program comparisons, restoring verified source costs.

Block checkpoints bind task identities, policy, parameters, decoder,
beam width and gate ceiling. Each successful proposal receives an
independent AIG evaluation before its nominal charge can be counted.
"""
from guidance import (code as guide_code,torch,np,Path,Counter,build,check,sha,visits)
from policybeam import search,best
from write_audit import verify,batches,identity,read,Solution
from rollout import prices
import time
import resource
import argparse
import hashlib
import json
import gzip
import re


def code():
    return sha(Path(__file__).read_bytes()+Path(__file__).with_name('write_audit.py').read_bytes()+
               guide_code().encode())


def dump(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def write(path,obj):
    tmp=path.with_suffix('.part')
    content=dump(obj)
    tmp.write_bytes(gzip.compress(content,compresslevel=4,mtime=0) if path.name.endswith('.gz') else content)
    tmp.replace(path)


def data(source,count):
    h=hashlib.sha256()
    records=[]
    for tag,seed,kind,body in batches(source,1190,'dev',count):
        p,inc=read(body)
        check(identity(p)==tag,'wrong relation')
        h.update(repr((tag,seed,body)).encode())
        records.append((tag,seed,p,inc))
    charges=prices([(p,[w]) for _,_,p,w in records])
    check(len(records)==len({r[0] for r in records})==count,'source size')
    return [(*row,c[0]) for row,c in zip(records,charges,strict=True)],h.hexdigest()


def decode(rows,model,width,limit,extra):
    start=time.process_time()
    clock=time.monotonic()
    prev=model.stats.copy()
    before=visits(model)
    req=[(p,limit) for _,_,p,_,_ in rows]
    plans,counts,meta=search(req,model,width,extra)
    winners=best(req,plans)
    make=time.process_time()-start
    details={}
    metrics=Counter()
    for row,chosen,expanded in zip(rows,winners,counts,strict=True):
        key,seed,p,inc,q=row
        answer,v=chosen
        metrics.update(tasks=1,original=q)
        sent=None
        if answer is not None:
            verify(p,answer)
            metrics.update(valid=1,improved=int(v<q),worse=int(v>q),gates=len(answer.gates),
                           saved=max(0,q-v),delta=q-v,shorter=int(len(answer.gates)<len(inc.gates)),
                           longer=int(len(answer.gates)>len(inc.gates)))
            sent=[answer.gates,answer.roots]
        details[key]=[seed,expanded,q,sent,v]
    routes=visits(model)-before
    return dict(rows=details,counts=metrics,decoder=meta,policy=model.stats-prev,
       routes={str(k):v for k,v in routes.items()},proposal_cpu=make,cpu=time.process_time()-start,
       wall=time.monotonic()-clock)


def replay(block,rows,width,limit,extra):
    check(set(block['rows'])=={r[0] for r in rows},'incomplete query set')
    candidates=[]
    for k,seed,p,w,u in rows:
        parent,m,q,program,v=block['rows'][k]
        check(seed==parent and 0<=m<=width*limit and q==u and
              ((program is None)==(v is None)),'observation')
        a=None
        if program:
            a=Solution(tuple(map(tuple,program[0])),tuple(program[1]))
            verify(p,a)
            check(len(a.gates)<=limit,'budget violation')
            if width==1:check(m==len(a.gates),'rolled back a decision')
        candidates.append((p,[a] if a else []))
    if any(z for p,z in candidates):
        charged=prices(candidates)
    else:charged=[[] for _ in candidates]
    metrics=Counter()
    for row,(p,z),actual in zip(rows,candidates,charged,strict=True):
        key,seed,_,w,q=row
        metrics.update(tasks=1,original=q)
        if not z:continue
        a=z[0]
        v=actual[0]
        check(block['rows'][key][4]==v,'reported cost')
        metrics.update(valid=1,improved=int(v<q),worse=int(v>q),gates=len(a.gates),saved=max(0,q-v),
            delta=q-v,shorter=int(len(a.gates)<len(w.gates)),longer=int(len(a.gates)>len(w.gates)))
    check(dict(metrics)==block['counts'] and metrics['valid']==block['decoder']['solved'] and
          sum(v[1] for v in block['rows'].values())==block['decoder']['expanded'],'totals')


def run(a):
    start=time.process_time()
    wall=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check(1<=a.count<=3072 and 1<=a.batch<=512,'workload')
    corpus,stamp=data(a.source,a.count)
    settings=[]
    for s in a.settings:
        check(re.fullmatch('[1-9][0-9]?x[1-9][0-9]?x[0-2]',s),'expected beam x gates x extra')
        w,l,e=map(int,s.split('x'))
        check(w<=24 and l<=10 and (w>1 or e==0),'unsupported schedule')
        settings.append((s,w,l,e))
    used=set()
    a.out.mkdir(exist_ok=True,parents=True)
    done=0
    for item in a.arms:
        name,spec=item.split('=',1)
        check(re.fullmatch('[a-zA-Z0-9]+',name) and name not in used,'invalid identifier')
        used.add(name)
        t=time.process_time()
        model,assets=build(spec)
        setup=time.process_time()-t
        for label,width,limit,extra in settings:
            folder=a.out/(name+'-'+label)
            folder.mkdir(exist_ok=True)
            cfg=dict(code=code(),name=name,policy=assets,width=width,limit=limit,
                     extra=extra,data=stamp,count=a.count,batch=a.batch)
            digest=sha(dump(cfg))
            path=folder/'config.json'
            if not path.exists():write(path,cfg)
            check(path.read_bytes()==dump(cfg),'identity changed')
            totals=Counter()
            cost=Counter()
            heads=Counter()
            paths=Counter()
            meta=Counter()
            blocks={}
            for i in range(0,len(corpus),a.batch):
                p=folder/('%05d.json.gz'%i)
                rows=corpus[i:i+a.batch]
                if not p.exists():
                    if a.until and done>=a.until:return
                    result=decode(rows,model,width,limit,extra)
                    write(p,dict(token=digest,offset=i,checksum=sha(dump(result)),record=result))
                    done+=1
                raw=p.read_bytes()
                packet=json.loads(gzip.decompress(raw))
                block=packet['record']
                check(packet['offset']==i and packet['token']==digest and
                      sha(dump(block))==packet['checksum'],'checkpoint changed')
                replay(block,rows,width,limit,extra)
                blocks[p.name]=sha(raw)
                totals.update(block['counts'])
                cost.update({k:block[k] for k in ('cpu','wall','proposal_cpu')})
                heads.update(block['policy'])
                paths.update(block['routes'])
                meta.update(block['decoder'])
                if i%(a.batch*6)==0:print(name,label,i,totals['valid'],round(cost['cpu'],3))
            check(totals['tasks']==a.count,'coverage')
            result=dict(config=cfg,totals=totals,cost=cost,setup_cpu=setup,heads=heads,decoder=meta,
                    routed_states=sum(paths.values()),paths_used=len(paths),blocks=blocks,
                    peak_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0)
            write(folder/'report.json',result)
            print('result',name,label,totals['valid'],totals['improved'],totals['worse'],
                   round(totals['saved']/totals['original'],6),round(totals['delta']/totals['original'],6),
                   round(cost['proposal_cpu'],3),round(setup,3),len(paths))
        del model
    print('invocation',round(time.process_time()-start,3),round(time.monotonic()-wall,3))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','out'):p.add_argument(k,type=Path)
    p.add_argument('arms',nargs='+')
    p.add_argument('--settings',nargs='+',default=['1x7x0','1x10x0','4x10x0'])
    for k,v in dict(count=512,batch=128,until=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
