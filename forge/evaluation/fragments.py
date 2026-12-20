"""Isolated two-output regions from the sealed CPU panel.

Recompute all legal codes using downstream observations, discard signatures
shared with the synthetic libraries, and re-evaluate every observable row
of every proposed solution before mapping. No changes are written to RTL.
"""
from pathlib import Path
from collections import Counter
import time,resource,argparse,json,tempfile,shutil
from lock import verify,environment,h
from measure import read,hashed,require
from proof import inspect_source,reason,digest,cpu
from models import Models,Compiler,abc
from fold_guard import invariant,read_index,DEFAULT
from measured import extract,witness,identity,Enumerate,axes
from isolated import write
from map_cost import measured,validate,stamp
from forecast import dispatch
from specification import Problem
from support_drop import intervene

LIMIT=64
PROPOSALS=256
DEPTH=7
KEYS=['fixed','compact','unchanged','sparse','shuffle','repair','forecast','budget','arbiter','movement','movement-off','triangle']

def choices(plans,keys):
    out={}
    for k in keys:
        base='trace' if k=='triangle' else ('forecast' if k=='budget' else k)
        p=plans[base][2 if k=='triangle' else 0]
        cfg={role:p[role] for role in ('method','pair','contraction','ablation','correction','bypass','forecast') if role in p}
        require(cfg['contraction']==1,'contract policy')
        if k=='budget':cfg['priority']='budget'
        out[k]=cfg
    return out

def candidates(module,excluded,seen):
    g=abc(Compiler(module,1).run(),1)
    view=Enumerate(g)
    counts=Counter()
    available={}
    for p,cases in view.proposals(limit=PROPOSALS,depth=3,cap=8):
        counts['inspected']+=1
        q=cases[0]
        old=witness(g,q)
        if not 2<=len(old.gates)<=10:
            counts['size']+=1
            continue
        sig=invariant(len(p.inputs),p.allowed)
        if sig in excluded:
            counts['synthetic']+=1
            continue
        if sig in available or sig in seen:
            counts['duplicates']+=1
            continue
        source,output=extract(g,view,q)
        if not source.out:
            counts['constant_or_wire']+=1
            continue
        mask,x=axes(source.n)
        keep={0,mask,*x}
        targets=[]
        for v in output:
            if v not in keep:
                targets.append(v)
                keep.add(v)
        validate(source,targets)
        available[sig]=(q,source,output,targets,len(old.gates))
    keys=sorted(available)[:LIMIT]
    counts['sampled']=len(keys)
    counts['unused']=len(available)-len(keys)
    return g,view,{k:available[k] for k in keys},counts

def source_panel(cases,root,out,index):
    seen=set()
    panel=[];rejections={};log={}
    for row in sorted(cases,key=lambda r:r['id']):
        path=(root/row['file']).resolve()
        require(path.is_relative_to(root.resolve()) and h(path)==row['sha256'],'input')
        key=row['id']
        try:
            with tempfile.TemporaryDirectory(dir=out) as d:
                mod,_=inspect_source(path.read_bytes(),row['top'],Path(d)/'front',row['benchmark'])
        except Exception as e:
            rejections[key]=reason(e)
            continue
        g,v,items,stats=candidates(mod,index,seen)
        seen.update(items)
        log[key]=stats
        for sig,(q,base,output,targets,n) in items.items():
            panel.append((key,sig,g,v,q,base,output,targets,n))
        print(key,dict(stats),flush=True)
    return panel,log,rejections

def solve_batch(group,net,width,mode):
    counter=Counter()
    req=[]
    for _,_,_,_,q,_,_,_,n in group:
        p=q.problem
        legal,fields=intervene(len(p.inputs),p.allowed,q.goal,mode=mode)
        task=Problem(p.inputs,legal,p.mask)
        counter.update(fields)
        req.append((task,min(DEPTH,n)))
    plans,expansion=dispatch(req,('contract',1,net),beam=width,limit=DEPTH,extra=0)
    results=[]
    for item,answers,steps,(task,_) in zip(group,plans,expansion,req,strict=True):
        name,sig,g,view,q,base,output,targets,n=item
        trial=base
        if answers:
            best=answers[0].verify(task).verify(q.problem)
            changed=best.run(q.problem)!=q.goal
            require(changed or task==q.problem,'incumbent escaped')
            counter.update(changed_roots=int(changed))
            require(len(best.gates)<=min(DEPTH,n),'excess steps')
            trial,border=extract(g,view,q,best)
            require(output==border,'different observable table')
            validate(trial,targets)
            counter.update(solved=1,coupled=int(not q.problem.cartesian()),mutual=int(q.nonlocal_change(best)))
        counter.update(expanded=int(steps))
        results.append((trial,bool(answers)))
    return results,counter

def graph_id(g):
    return digest(g.binary())

def evaluate_group(group,runner,policies,widths,measure=measured):
    records=[];graphs={};costs={}
    for name,sig,g,v,q,base,output,targets,n in group:
        key=graph_id(base)
        graphs[key]=base
        records.append(dict(case=name,relation=sig,arity=len(q.divisors),gates=n,
                    coupled=not q.problem.cartesian(),assignment_rows=q.problem.mask.bit_count(),
                    source=key,programs={}))
    for label,cfg in policies.items():
        t=cpu()
        net=runner.prepare(cfg)['pair']
        load=cpu()-t
        for width in widths:
            key=label+'-'+str(width)
            start=cpu()
            results,count=solve_batch(group,net,width,cfg.get('intervene','plain'))
            for row,(trial,solved) in zip(records,results,strict=True):
                tag=graph_id(trial)
                graphs.setdefault(tag,trial)
                row['programs'][key]=[tag,solved]
            costs[key]=dict(count,load=load if width==widths[0] else 0.,cpu=cpu()-start)
    keys=sorted(graphs)
    t=cpu()
    metrics={}
    for lo in range(0,len(keys),64):
        ids=keys[lo:lo+64]
        metrics.update(zip(ids,measure([graphs[k] for k in ids]),strict=True))
    return dict(cases=records,networks=len(keys),mapping_cpu=cpu()-t,costs=costs,metrics=metrics)


def summarize(parts):
    totals={};by_case={};costs={}
    for chunk in parts:
        for key,values in chunk['costs'].items():
            costs.setdefault(key,Counter()).update(values)
        metrics=chunk['metrics']
        for row in chunk['cases']:
            a,s,_=metrics[row['source']]
            for key,(tag,ok) in row['programs'].items():
                b,t,_=metrics[tag]
                timed=s is not None and t is not None and min(s,t)>=0
                saved=max(0.,a-b) if timed else 0.
                for table in (totals,by_case.setdefault(row['case'],{})):
                    table.setdefault(key,Counter()).update(before=a,after=b,solved=int(ok),
                       wins=int(saved>0),larger=int(b>a),untimed=int(not timed),saved=saved,n=1)
    for table in [totals,*by_case.values()]:
        for data in table.values():
            data['gain']=data['saved']/data['before']
            data['raw_gain']=1.-data['after']/data['before']
    return dict(totals=totals,by_case=by_case,costs=costs,
                networks=sum(c['networks'] for c in parts),mapping_cpu=sum(c['mapping_cpu'] for c in parts))

def run(a):
    start=cpu();w=time.monotonic()
    if a.development:
        plans=read(a.development)
        fixed='development-'+hashed(plans)
    else:
        seal=verify()
        fixed=seal['identity']
        plans=seal['recipe']['plans']
    selected=choices(plans,a.arms)
    policies={name if mode=='plain' else name+'-'+mode:dict(cfg,intervene=mode)
              for name,cfg in selected.items() for mode in a.interventions}
    cases=read(a.cases)
    require(len(cases)==len(set(r['id'] for r in cases)),'duplicate design')
    home=a.output
    home.mkdir(exist_ok=True,parents=True)
    tasks,locations,errors=source_panel(cases,a.input,home,read_index())
    runner=Models()
    for cfg in policies.values():runner.prepare(cfg)
    key=dict(frozen=fixed,panel=hashed(cases),config=policies,tools=environment(),index=h(DEFAULT),
            methods=runner.meta,mapper=stamp(),sta=h(shutil.which('sta')),widths=[1,4],limit=DEPTH,
            tasks=hashed([(i,s,identity(q.problem),graph_id(base)) for i,s,g,v,q,base,*rest in tasks]))
    prepare=cpu()-start
    require(bool(tasks),'no independent nontrivial regions')
    parts=[]
    for offset in range(0,len(tasks),48):
        path=home/f'batch-{offset:05d}.json'
        if path.exists():
            value=read(path)
            require(value['key']==hashed(key) and value['offset']==offset,'mismatched checkpoint')
        else:
            t=cpu();tick=time.monotonic()
            value=evaluate_group(tasks[offset:offset+48],runner,policies,key['widths'])
            value.update(key=hashed(key),offset=offset,cpu=cpu()-t,wall=time.monotonic()-tick,
                         peak_self=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                         peak_child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
            write(path,value)
        print('batch',offset,value['networks'],round(value['cpu'],2),flush=True)
        parts.append(value)
    totals=summarize(parts)
    result=dict(config=key,regions=locations,unsupported=errors,
                prepare=prepare,invocation=[cpu()-start,time.monotonic()-w],
                gpu_seconds=0,all_batches=sum(d['cpu'] for d in parts),**totals)
    write(home/'report.json',result)
    for name,q in totals['totals'].items():
        print(name,q['solved'],q['wins'],q['larger'],round(q['gain'],6),round(q['raw_gain'],6),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('input','cases','output'):p.add_argument(k,type=Path)
    p.add_argument('--development',type=Path)
    p.add_argument('--interventions',nargs='+',choices=['plain','point','single','square'],default=['plain'])
    p.add_argument('--arms',nargs='+',choices=KEYS,default=KEYS)
    p.add_argument('--nangate45-2ns',action='store_true',required=True)
    run(p.parse_args())

