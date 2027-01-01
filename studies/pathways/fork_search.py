"""Let a learned gate choice open an alternative to a cheap construction.

Reserve part of the search width for deliberately leaving the incumbent
DAG. Each fork must commit a signed gate absent from the incumbent's
ready set, including all equivalent orderings of those ready gates. Its
two retention decisions are part of the intervention. A tail can exploit
the new wire freely. Reject every reconstruction where pruning erases the
decision or any earlier instruction. No target-side teacher is an input.
"""
from recurrent import (cpu,sha,raw,check,Path,Problem,Counter,defaultdict,order,
            torch,accelerated)
from credit import np,ready,first,moves,after,columns,solution,Solution
from live import close
from programs import compact
from decisions import observe
from branches import Place,bind,residual
from witness import shape
import terminals as tm
import recurrent,branches
from dataclasses import dataclass

METHODS=('structural','uniform','posterior','delta','ratio','flipped','root')


def code():return sha(Path(__file__).read_bytes()+(branches.code()+recurrent.code()).encode())


@dataclass(frozen=True)
class Plan:
    width:int=64
    chunk:int=8
    schedule:tuple=(0,2,4,0,2)
    slots:int=128
    horizon:int=10
    novel:bool=True

    def validate(self):
        check(1<=self.width<=64 and 0<self.chunk and len(self.schedule)*self.chunk<self.width
             and len(self.schedule)<=8 and 1<=self.slots<=512 and self.horizon==10 and
             all(type(t)==int and 0<=t<=8 for t in self.schedule) and
             type(self.novel)==bool,'invalid schedule')


def native(requests,width,slots):
    check(width>0 and len(requests)<=512,'native width')
    return tm.search(requests,tm.Settings(width,0,0,0,0,(0,1)),None,tm.empty(),slots)


def positions(j,p,w,levels):
    # Live IDs follow the emitted serialization. Recompute the residual
    # assignment domain after each commitment, including both keep bits.
    n=len(p.inputs)
    ids=tuple(range(n))
    q=p
    origin=w
    for t in range(1+max(levels)):
        if not 2<=len(ids)<=10 or close(q.inputs,q) is not None:break
        paths=ready(len(ids),w) if w else {}
        if t in levels:
            yield t,Place(j,q,p,ids,origin.gates[:t] if t else (),tuple(sorted(paths)))
        if t==max(levels) or w is None or not w.gates:break
        controls=[e for e,pos in paths.items() if pos==0]
        check(len(controls)==1,'incompatible first gate')
        e=controls[0]
        a,b,k=w.gates[0]
        check(origin.gates[t]==(ids[a],ids[b],k),'changed prefix')
        q,w=first(q,w,e,0)
        ids=tuple(ids[i] for i in after(len(ids),a,b,e%4))+(n+t,)


def alternatives(batch,method,actor,parent,settings,stats):
    ratings={}
    groups=defaultdict(list)
    for addr,pos in batch.items():groups[len(pos.ids)].append((addr,pos))
    for n,group in sorted(groups.items()):
        for off in range(0,len(group),64):
            entries=group[off:off+64]
            problems=[q.spec for _,q in entries]
            _,conventional=observe(problems)
            if method in ('posterior','root','flipped','delta','ratio'):
                check(actor is not None,'missing writer')
                value=tm.prior(problems,actor)
                stats['forecasts']+=len(problems)
                if method in ('delta','ratio'):
                    check(parent is not None,'no reference')
                    before=tm.prior(problems,parent)
                    value=(value-before) if method=='ratio' else (value+2*(value-before))
                    stats['forecasts']+=len(problems)
                if method=='flipped':value=-value
            for j,(addr,pos) in enumerate(entries):
                allowed=np.flatnonzero(conventional[j]>=0)
                if method=='structural':est=-conventional[j]
                elif method=='uniform':
                    seed=int(sha(raw([pos.spec.inputs,pos.spec.allowed,'branch.1']))[:16],16)
                    est=np.random.default_rng(seed).random(conventional.shape[1])
                else:est=value[j]
                ranked=allowed[np.argsort(-est[allowed],kind='stable')]
                duplicate={e//4 for e in pos.ref} if settings.novel else set()
                selected=[]
                for e in map(int,ranked):
                    if e//4 in duplicate:continue
                    k=n-1+(e%4).bit_count()
                    if not 2<=k<=min(10,settings.horizon-len(pos.gates)+1):continue
                    selected.append(e)
                    duplicate.add(e//4)
                    if len(selected)==len(settings.schedule):break
                ratings[addr]=selected
                stats.update(decisions=1,eligible=len(allowed))
    return ratings


def solve(requests,actor,method,settings=Plan(),parent=None,copies=4):
    settings.validate()
    check(method in METHODS and 1<=len(requests)<=512 and copies in (1,4),'request')
    start=cpu()
    reqs=[(compact(p),l) for p,l in requests]
    check(all(2<=len(p.inputs)<=10 and 1<=l<=settings.horizon and p.mask.bit_length()<=256
             for p,l in reqs),'domain')
    base=settings.width-settings.chunk*len(settings.schedule)
    pools,firsts,totals,primary=native(reqs,base,settings.slots)
    leaders=order(reqs,pools,None,'cut4',copies)
    roster=[]
    available={}
    levels=(0,)*len(settings.schedule) if method=='root' else settings.schedule
    for j,((p,l),selected) in enumerate(zip(reqs,leaders,strict=True)):
        winner=selected[0] if selected else None
        for depth,state in positions(j,p,winner,levels):
            if depth+1<l:available[j,depth]=state
        roster.append(dict(incumbent=None if winner is None else sha(raw([winner.gates,winner.roots])),
                           initial=len(pools[j]),forks=[]))
    t=cpu()
    stats=Counter(queries=len(reqs),expanded=primary['expanded'],calls=primary['calls'],
            scored=primary['scored'],terminal=primary['terminal'],default=primary['solved'])
    rankings=alternatives(available,method,actor,parent,settings,stats)
    stats['forecast_cpu']=cpu()-t
    jobs=[]
    legs=[]
    for j,(p,l) in enumerate(reqs):
        for depth in levels:
            candidate=(j,depth)
            if not rankings.get(candidate):candidate=(j,0)
            if not rankings.get(candidate):continue
            pos=available[candidate]
            edge=rankings[candidate].pop(0)
            spec,ids,gates=residual(pos,edge)
            if len(ids)>l-len(gates)+2:continue
            jobs.append((j,pos,edge,ids,gates))
            legs.append((spec,l-len(gates)))
    output=[list(group) for group in pools]
    present=[{shape(w,len(p.inputs)) for w in z} for (p,l),z in zip(reqs,pools,strict=True)]
    for k in range(0,len(jobs),512):
        choices,unused,count,usage=native(legs[k:k+512],settings.chunk,
                                    max(4,settings.slots//len(levels)))
        stats.update({f:usage[f] for f in ('expanded','calls','scored','terminal')})
        for (j,pos,edge,ids,gates),sols,c in zip(jobs[k:k+512],choices,count,strict=True):
            totals[j]+=c
            old=len(output[j])
            for tail in sols:
                w,dropped=bind(pos.source,ids,gates,tail)
                if dropped:
                    stats['lost']+=1
                    continue
                check(w.gates[:len(gates)]==gates,'forced edge lost')
                signature=shape(w,len(pos.source.inputs))
                if signature in present[j]:
                    stats['duplicate']+=1
                    continue
                present[j].add(signature)
                output[j].append(w)
            nnew=len(output[j])-old
            stats.update(forks=1,completed=bool(sols),new=nnew,productive=int(nnew>0))
            roster[j]['forks'].append([len(gates)-1,edge,len(sols),nnew])
    for row,(p,l),choices,total in zip(roster,requests,output,totals,strict=True):
        check(len(choices)==len(set(choices)) and all(
            w.verify(p)==w.prune(len(p.inputs)) and len(w.gates)<=l for w in choices),'unverified list')
        row.update(total=len(choices),expansions=total)
        check(row['total']==row['initial']+sum(q[-1] for q in row['forks']),'wrong contributions')
    check(sum(totals)==stats['expanded'],'wrong expansion tally')
    stats.update(solved=sum(map(bool,output)),programs=sum(map(len,output)),cpu=cpu()-start)
    return output,roster,stats
