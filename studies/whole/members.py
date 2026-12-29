"""Compile symbolic cells, readout programs and sparse completions together.

A candidate is a complete bit transducer, including its control-indexed
phase convention. Every neural write must satisfy the original state
relation even if the projected problem admitted additional completions.
The compiler can then change the internal carry code at individual bits.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'closure'))
from commission import (Generator,all_codes,Extended,compile_queries,worker,entries,torch,raw,
        sha,cpu,time,require,library,verify,complete,processor,sources,rtl,measure,write,
        read,restore,reference,arm,stamp,validate,outcome,json,argparse,Counter,resource,
        db_open,zlib,fetch,random,np,gc,code as sparse)
sys.path.insert(0,str(ROOT/'grafts'))
from wideclient import open_solver
sys.path.insert(0,str(ROOT/'arrival'))
from bitprice import (Mosaic,invariant,sign,base,Bypass,candidates,single_core,
                      load,normalize,rebuild,Agent,code as spatial)
from types import SimpleNamespace
from dataclasses import dataclass
from contextlib import contextmanager
from copy import copy


def code():
    return sha(Path(__file__).read_bytes()+(spatial()+sparse()).encode()+
        b''.join((ROOT/'grafts'/t).read_bytes() for t in ('wideclient.py','widebeam.py','packed256.cpp')))


@dataclass
class Cell:
    key:str
    x:object
    signature:str
    receipt:dict


@contextmanager
def solver(a):
    if a.writer in ('none','seed'):
        yield {},None
    elif a.writer=='sweep':
        with open_solver(a) as serv:yield serv
    else:
        with worker(a) as serv:yield serv


def doors(v,w,lib,style):
    # Skip the costly projection if the caller specifically requests
    # only traditional constructions.
    for k,b in all_codes(v,w,style,lib):
        yield k,b,dict(generator='conventional')


def nominated(v,w,lib,brain,solve,a):
    t=cpu()
    ctx=Extended.make(v,w,lib)
    actions=ctx.proposed(brain,a.seed,a.budget)
    seeds,seq=ctx.finish(actions)
    q=list(compile_queries(ctx,actions,a.inputs,a.questions)) if solve is not None else []
    tasks={r.id:r.task for r in q}
    require(len(tasks)<=a.questions,'query limit')
    track=dict(nominations=actions,requests=len(tasks),hypotheses=len(q),
        payload=sha(raw(tasks)),seed=sha(raw(seq)),prepare=cpu()-t)
    answers=[]
    if tasks:
        y=solve(tasks)
        require(set(y['out'])==set(tasks),'outcomes')
        options,counts=entries(q,y['out'],w,a.reuse)
        track.update(reply=sha(raw(y['out'])),decoder_cpu=y['cpu'],stats=counts,
             visits=sum(r['expanded'] for r in y['out'].values()),experts=len(y.get('experts',{})))
        # Pick two different completions. A second decoder is preferable
        # to a second formula for exactly the same emitted bits.
        if options:
            first=min(options,key=lambda x:x[1]['price'])
            chosen=[first]
            alt=[z for z in options if z[1]['decoder']!=first[1]['decoder']]
            other=alt or [z for z in options if z[1]['seal']!=first[1]['seal']]
            if other:
                chosen.append(min(other,key=lambda z:z[0].graph(w,'bk').score()))
            for i,(b,d) in enumerate(chosen):
                c=y['out'][d['request']]['candidates'][d['rank']]
                answers.append(('pair'+str(i),b,dict(d,generator=a.writer,solution=sha(raw(c)))))
    if seeds:
        b,d=min(seeds,key=lambda item:item[1]['estimate'])
        answers.append(('readout',b,dict(d,generator='seed')))
    track.update(cpu=cpu()-t)
    return answers,track


def assemble(values,w,lib,brain,solve,a):
    start=cpu()
    slots={}
    seen={}
    duplicates={}
    options=[]
    if not a.sparse_only:options.extend(doors(values,w,lib,a.style))
    logs={}
    if a.writer!='none':
        forms,logs=nominated(values,w,lib,brain,solve,a)
        options+=forms
    for name,b,meta in options:
        invariant(values,b)
        key=sign(b)
        if key in seen:
            duplicates[name]=seen[key]
            continue
        seen[key]=name
        slots[name]=Cell(name,b,key,meta)
    logs.update(allotted=len(options),aliases=duplicates,
                members={k:[v.signature,v.receipt] for k,v in slots.items()},
                seed_cpu=cpu()-start)
    require(len(slots)<=8,'too many cells')
    return slots,logs


def tag(x):return sha(raw(x))


def forward_pack(w,step):
    # Use local group summaries in the lower half, then ripple above.
    return Bypass(tuple(step if j%step==0 and j<=w//2 else 1 for j in range(1,w)))


def programs(cells,values,w,source,a):
    """Generate the two sets before any measurements are made.

    The wide program has 24 regular slots and at most 18 mixed slots.
    Uniform variants may spend the full budget on fixed trees. The
    extra homogeneous probes for the planner are accounted separately.
    """
    if not cells:return [],{}
    bank=tuple(v.x for v in cells.values())
    labels=list(cells)
    assignments=[]
    k=len(bank)
    extra=0
    context={}
    if k>=2 and a.mix:
        learned,context=candidates(values,bank,w,source,a.head,a.shuffle)
        extra=context['queries']
        assignments.extend((q,t,dict(d,kind='mixed')) for q,t,d in learned)
    # Everyone receives every homogeneous ripple, Brent-Kung and
    # Sklansky implementation. Spend unused slots on additional trees.
    settings=[base(w-1,k) for k in ('bk','linear','sk')]
    if not a.mix:
        # Provide the classical arm with mixed cuts as well when requested.
        # These do not use any neural price or an observed placement.
        if a.patterns and 'flat1' in cells and 'flat2' in cells:
            for u,v in [('flat1','flat2'),('flat2','flat1')]:
                for cut in (w//2,w//4,3*w//4):
                    seq=(labels.index(u),)*cut+(labels.index(v),)*(w-cut)
                    for tree in (forward_pack(w,3),base(w-1,'linear'),base(w-1,'bk')):
                        if len(assignments)>=a.cap-3*k:break
                        assignments.append((seq,tree,dict(kind='pattern',changes=1)))
    settings.extend([forward_pack(w,3),forward_pack(w,2),base(w-1,'ks')])
    settings.extend(Bypass(tuple(d if j%d==0 else 1 for j in range(1,w)))
                    for d in (2,3,4,5,6,7,8))
    for tree in settings:
        for i in range(k):
            if len(assignments)+extra>=a.cap:break
            assignments.append(((i,)*w,tree,dict(kind='uniform',changes=0)))
    require(len(assignments)+extra<=a.cap,'query ceiling')
    pool={}
    for seq,tree,meta in assignments:
        path=tuple(labels[j] for j in seq)
        plan=dict(cells=path,carry=normalize(tree))
        seal=tag(plan)
        if seal in pool:continue
        block=single_core(values,bank,seq)
        event=dict(plan,origin=meta,seal=seal)
        pool[seal]=(block,tree,event)
    return list(pool.values()),dict(allocated=len(assignments),distinct=len(pool),probes=extra,
            signals=tag(context),queries=len(assignments)+extra)


def interpret(cells,values,w,plan):
    seq=tuple(list(cells).index(j) for j in plan['cells'])
    tree=rebuild(w,plan['carry'])
    require(tag(dict(cells=plan['cells'],carry=plan['carry']))==plan['seal'],'changed instructions')
    return single_core(values,tuple(t.x for t in cells.values()),seq),tree



def published_pattern(w):
    """Development-informed nonuniform carry control.

    The 32-bit schedule copies the five lower segments observed in
    the exposed Amber intervention. Truncate if necessary and ripple
    for any remaining width. No new fit.
    """
    jump=[]
    for k in (2,4,3,3,2):
        if len(jump)+k>=w:break
        jump.extend([1]*(k-1)+[k])
    jump.extend([1]*(w-1-len(jump)))
    return Bypass(tuple(jump))


def prior(cells,w):
    # Regular, fast and mixed respectively. These are a competitor's
    # own three complete submissions. They receive the same outer checks.
    for name,tree in [('flat1',base(w-1,'linear')),('flat2',base(w-1,'bk')),
                        ('combined',published_pattern(w))]:
        if name=='combined':
            cut=max(1,min(w-1,round(w*14/32)))
            words=['flat2']*cut+['flat1']*(w-cut)
        else:words=[name]*w
        if not set(words)<=cells.keys():continue
        plan=dict(cells=words,carry=normalize(tree))
        yield dict(plan,seal=tag(plan),origin=dict(kind='prior',changes=int(name=='combined')))

