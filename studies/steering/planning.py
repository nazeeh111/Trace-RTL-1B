"""Generate complete steering programs by intervening on residual words.

An intermediate choice is evaluated with several provisional completions.
The nonmonotone planner may retain a branch whose provisional cost rises.
Record every candidate path so that this comparison can be audited.
"""
from simulator import (np,torch,restore,Path,check,code,predict,risk,file_sha,sha,path)
from factors import expand
from routing import verify,emit,raw,uniform,lru_cache,actions
from dataclasses import dataclass
from collections import Counter
import time
import argparse


def version():return sha(Path(__file__).read_bytes()+code().encode())


@lru_cache(None)
def suffixes(k,n):
    options=[]
    for b,d in [(1,False),(2,True),(2,False),(3,True),(1,True),(3,False)]:
        p=uniform(k,b,d)
        if p not in options:options.append(p)
    return options[:n]


@dataclass
class Cursor:
    data:np.ndarray
    steps:tuple
    moves:tuple
    witness:float


def complete(data,plan):
    seq=[]
    for a in plan:
        opts=expand(data,(a,))
        seq.append(opts.x[0])
        data=opts.children[0]
    check(len(data)==1,'unfinished')
    return tuple(seq)


def price(xs):return sum(float(s[0]) for s in xs)


def search(t,net,*,beam=2,probes=3,monotone=False,margin=.15,
           shuffled=False,examine=False,take=1):
    check(1<=beam<=16 and 1<=probes<=6 and 1<=take<=3,'search budget')
    check(net is None or not net.cfg['structure'],'expect trajectory-only network')
    cases={}
    previous={}
    accepted={}
    lineage={}
    count=Counter()
    incumbent=uniform(t.selectors)
    initial=price(complete(t.data,incumbent))
    frontier=[Cursor(t.data,(),(),initial)]
    for depth in range(t.selectors):
        if not frontier:break
        events={}
        pool=[]
        for cur in frontier:
            opts=expand(cur.data)
            count['expansions']+=len(opts.moves)
            for move,x,child in zip(opts.moves,opts.x,opts.children,strict=True):
                moves=cur.moves+(move,)
                prefix=cur.steps+(x,)
                plans=[]
                for suffix in suffixes(len(child).bit_length()-1,probes):
                    seq=moves+suffix
                    if seq not in cases and seq not in events:
                        events[seq]=np.stack(prefix+complete(child,suffix))
                    plans.append(seq)
                # The first completion always uses unmodified binary order.
                # This diagnostic is an estimated price, never a measured gain.
                binary=plans[0]
                witness=previous.get(binary)
                if witness is None:witness=price(events[binary])
                pool.append((moves,child,prefix,plans,witness,cur.witness))
        if events:
            seqs=list(events)
            a,s=predict(net,list(events.values()))
            costs=risk(a,s,margin).tolist()
            if shuffled:
                # Keep the area/time distribution and destroy state alignment.
                import random
                random.Random('scramble-predictions/'+t.digest()+'/'+str(depth)).shuffle(costs)
            for seq,v in zip(seqs,costs,strict=True):
                cases[seq]=float(v)
                previous[seq]=price(events[seq])
        candidates=[]
        for moves,child,prefix,plans,witness,baseline in pool:
            more=witness>baseline
            count['increases']+=more
            lineage[moves]=(witness,baseline)
            if monotone and more:continue
            score=min(cases[p] for p in plans)
            # Both modes rank all observed completions. For the monotone
            # control, test even the unexpanded suffix before emitting it.
            for plan in plans:accepted[plan]=cases[plan]
            if len(child)>1:candidates.append((score,moves,Cursor(child,prefix,moves,witness)))
        # A binary completion always preserves the provisional witness.
        frontier=[c for v,p,c in sorted(candidates,key=lambda a:(a[0],a[1]))[:beam]]
        count['retained']+=len(frontier)
        count['kept_increases']+=sum(c.witness>lineage[c.moves][1] for c in frontier)
    if not accepted:accepted[incumbent]=cases[incumbent]
    ordered=sorted(accepted,key=lambda p:(accepted[p],p))
    count.update(programs=len(cases),ranked=len(accepted))
    seen=set()
    result=[]
    for plan in ordered:
        if len(result)==take:break
        # Replay all transient costs including any provisional suffix.
        rows=[initial]
        offset=0
        k=t.selectors
        for j,move in enumerate(plan):
            k-=move[0].bit_count()
            p=plan[:j+1]+uniform(k)
            rows.append(price(path(t,p)))
            if rows[-1]>rows[-2]:offset+=1
        if monotone and offset:continue
        g=verify(t,emit(t,plan))
        h=sha(g.binary())
        if h in seen:continue
        seen.add(h)
        check(rows[-1]==previous[plan],'incremental costing')
        result.append(dict(plan=plan,graph=h,estimate=rows[-1],transient=rows,
                           increases=offset,score=accepted[plan]))
    if examine:
        for p in cases:check(previous[p]==price(path(t,p)),'rollout')
    return result,dict(count)


if __name__=='__main__':
    from tablegen import FAMILIES,create
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('net',type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    net,info=restore(a.net)
    stats=Counter()
    start=time.process_time()
    for family in FAMILIES['train']:
        for i in range(3):
            t=create(family,i)
            if t is None:continue
            for advisor in (None,net):
                for monotone in [True,False]:
                    options,count=search(t,advisor,monotone=monotone,examine=(t.selectors<=5),take=3)
                    stats.update(count)
                    stats.update(cases=1,output=len(options),reversed=int(options[0]['increases']>0))
    print('rollouts',dict(stats),time.process_time()-start)
