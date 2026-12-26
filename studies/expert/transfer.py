"""Exploratory transfer to the already evaluated CPU-region panel.

Preserve the exclusion index, case order, limits, mapper and row checks
of the frozen primary analysis. This procedure measures local changes,
never deploys a replacement and never modifies the primary results.
"""
from author import (propose,Runtime,restore,code as program_code,MODES)
from pathlib import Path
import sys
import argparse
import json
import torch
import time
import shutil
import resource
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent
PANEL=HERE.parents[1]/'forge'/'evaluation'
# Keep the legacy compiler's unqualified "fusion" import isolated
# from the newer training module of the same name in this directory.
sys.path[:]=[v for v in sys.path if Path(v).resolve()!=HERE]
sys.path.insert(0,str(PANEL))
import fragments as f


def assembler(tasks,mode,net,budget):
    groups=defaultdict(list)
    for i,item in enumerate(tasks):
        p=item[4].problem
        groups[len(p.inputs)].append((i,p,min(f.DEPTH,item[-1])))
    results=[None]*len(tasks)
    for n,rows in groups.items():
        ids,batch,limits=zip(*rows)
        for k,info in zip(ids,propose(batch,limits,mode,net,**budget),strict=True):results[k]=info
    return results


def evaluate(group,plans):
    graphs={}
    entries=[]
    for name,sig,g,v,q,base,output,targets,n in group:
        token=f.graph_id(base)
        graphs[token]=base
        entries.append(dict(case=name,relation=sig,arity=len(q.divisors),gates=n,
                           coupled=not q.problem.cartesian(),assignment_rows=q.problem.mask.bit_count(),
                           source=token,programs={}))
    costs={}
    for key,(mode,net,budget) in plans.items():
        start=f.cpu()
        seq=assembler(group,mode,net,budget)
        stats=Counter()
        for item,(a,s),entry in zip(group,seq,entries,strict=True):
            name,sig,g,v,q,base,output,targets,n=item
            stats.update(s)
            h=base
            if a is not None:
                a.verify(q.problem)
                f.require(len(a.gates)<=min(f.DEPTH,n),'different horizon')
                h,border=f.extract(g,v,q,a)
                f.require(output==border,'different observable table')
                f.validate(h,targets)
                stats.update(solved=1,changed_roots=int(a.run(q.problem)!=q.goal),
                             coupled=int(not q.problem.cartesian()),mutual=int(q.nonlocal_change(a)))
            token=f.graph_id(h)
            graphs.setdefault(token,h)
            entry['programs'][key]=[token,a is not None]
        costs[key]=dict(stats,cpu=f.cpu()-start)
    start=f.cpu()
    ids=sorted(graphs)
    metrics={}
    for i in range(0,len(ids),64):
        keys=ids[i:i+64]
        metrics.update(zip(keys,f.measured([graphs[k] for k in keys]),strict=True))
    return dict(cases=entries,networks=len(ids),mapping_cpu=f.cpu()-start,costs=costs,metrics=metrics)


def prepare(a):
    menus={'direct':dict(fan=1,iterate=False,micros=0),'retry':dict(fan=a.fan,iterate=False,micros=0),
           'depth':dict(fan=a.fan,iterate=True,micros=0),
           'timed':dict(fan=a.fan,iterate=False,micros=a.micros)}
    options={}
    plans={}
    models={}
    for item in a.arms:
        label,method=item.split('=',1)
        mode,_,path=method.partition('@')
        f.require(mode in MODES and label.isalnum() and label not in options,'method')
        tag=f.h(Path(path)) if path else None
        f.require(bool(tag)==(MODES[mode]>=2),'weight assignment')
        if tag and tag not in models:models[tag]=Runtime(restore(Path(path))[0])
        options[label]=dict(mode=mode,sha=tag)
        for stage in a.steps:
            plans[label+'-'+stage]=mode,models.get(tag),dict(menus[stage],cap=a.cap)
    return options,plans


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=f.cpu();w=time.monotonic()
    f.require(a.nangate45_2ns and a.fan>=1 and a.cap>0 and a.micros>=1,'budget or contract')
    seal=f.verify()
    options,plans=prepare(a)
    panel=f.read(a.cases)
    f.require(len(panel)==len(set(r['id'] for r in panel))==25,'CPU panel only')
    a.out.mkdir(exist_ok=True,parents=True)
    tasks,info,errors=f.source_panel(panel,a.input,a.out,f.read_index())
    tag=f.hashed([(i,s,f.identity(q.problem),f.graph_id(base)) for i,s,g,v,q,base,*rest in tasks])
    f.require(tag==a.identity and len(tasks)==1142,'different panel')
    key=dict(algorithm=f.h(Path(__file__)),code=program_code(),frozen_parent=seal['identity'],
             index=f.h(f.DEFAULT),tools=f.environment(),sta=f.h(shutil.which('sta')),mapper=f.stamp(),
             panel=f.hashed(panel),arms=options,steps={k:v[2] for k,v in plans.items()},tasks=tag)
    setup=f.cpu()-t
    parts=[]
    clock=0
    for offset in range(0,len(tasks),48):
        path=a.out/f'batch-{offset:05d}.json'
        if path.exists():
            block=f.read(path)
            digest=block.pop('digest')
            f.require(block['offset']==offset and f.hashed(key)==block['key'] and f.hashed(block)==digest,
                      'changed checkpoint')
        else:
            if a.until and clock>=a.until:return
            tic=f.cpu();start=time.monotonic()
            block=evaluate(tasks[offset:offset+48],plans)
            block.update(key=f.hashed(key),offset=offset,cpu=f.cpu()-tic,wall=time.monotonic()-start)
            f.write(path,dict(block,digest=f.hashed(block)))
            clock+=1
        parts.append(block)
        print('batch',offset,block['networks'],round(block['cpu'],2))
    summary=f.summarize(parts)
    result=dict(config=key,regions=info,unsupported=errors,prepare=setup,
                invocation=[f.cpu()-t,time.monotonic()-w],all_batches=sum(r['cpu'] for r in parts),
                peak_kib=max(resource.getrusage(i).ru_maxrss for i in (0,-1)),gpu_seconds=0,**summary)
    f.write(a.out/'report.json',result)
    for name,m in result['totals'].items():
        print(name,m['solved'],m['wins'],m['larger'],round(m['gain'],7),round(m['raw_gain'],7))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('input','cases','out'):p.add_argument(field,type=Path)
    p.add_argument('arms',nargs='+')
    p.add_argument('--steps',nargs='+',default=['direct','retry','depth'])
    p.add_argument('--nangate45-2ns',action='store_true')
    p.add_argument('--identity',default='e1ff8934e8a08807a1c89606a6b98caeea071a24a9000d4c7282b025d3acc697')
    for k,v in dict(cap=32768,fan=6,until=0,micros=500).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
