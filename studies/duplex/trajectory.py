"""Counterfactual predicate choices with exact feasible continuations.

Generate the behavior policy and every same-state intervention while
the training set is separate from test designs. A counterfactual price
is for this particular continuation, not an optimality certificate.
"""
from predicates import (Path,np,torch,raw,sha,cpu,time,resource,Counter,json,require,read,
    argparse,training,unpack,pack,Instantiated,Frame,Domain,cost,cheapest,complete,basis,
    support,number,branch,packet,bind,lru_cache,db_open,fetch,zlib,code as grammar,dataclass)
from capabilities import dataset
import itertools


def code():return sha(Path(__file__).read_bytes()+grammar().encode())


def assignment(dom,s):
    return tuple(packet(t,*x,dom.width-1) for t,x in zip(dom.values,s,strict=True))


def layout(dom,s):
    choice=assignment(dom,s)
    return Frame(dom,(),tuple((j,number(x>>j&1 for x in choice)) for j in range(dom.width)))


def nearest(state,reverse=False):
    """Coordinated legal completion with a local decoder smoothness cost."""
    dom=state.task
    words=[]
    for opts,live in zip(dom.records,state.bits,strict=True):
        v=tuple(word for i,word in enumerate(opts) if live>>i&1)
        words.append(v[::-1] if reverse else v)
    take=[v[0] for v in words]
    active=[i for i,x in enumerate(words) if len(x)>1]
    for _ in range(3):
        updates=0
        for i in active:
            adjacent=[take[i^(1<<k)] for k in range(dom.m)]
            def priority(x):return sum((x^y).bit_count() for y in adjacent),x!=take[i]
            z=min(words[i],key=priority)
            updates+=z!=take[i]
            take[i]=z
        if not updates:break
        active.reverse()
    goal=tuple(d[k] for d,k in zip(dom.records,take,strict=True))
    return layout(dom,goal),goal


def price_key(dom,words,tab):
    if words not in tab:
        q=Frame(dom,(),tuple(enumerate(words)))
        tab[words]=cost(q)
    return tab[words]


def bound(v):
    # Project onto each remaining pin independently. This score cannot
    # capture code conflicts introduced between later decisions.
    return sum(cheapest(v.task.m,a,b)[0] for a,b in v.forced.values())


def options(s):
    """Every legal concrete operation, keeping one representative per successor."""
    seen=set()
    for j,x in s.options():
        next_=s.next(j,x).solved()
        if next_.bits in seen:continue
        seen.add(next_.bits)
        yield (j,x),next_


def episode(dom,rng,slot,extra=True):
    root=dom.initial.solved()
    seen={}
    first,answer=nearest(root)
    local=cost(first)
    task=dom
    steps=[]
    state=root
    chosen_start=None
    cheapest_seen=local
    best=answer
    best_step=-1
    how=slot%4
    while state.forced:
        actions=list(options(state))
        offers=[]
        savings=[]
        for (j,x),child in actions:
            fees=[]
            for reverse in range(1+int(extra and bool(child.forced))):
                q,proposal=nearest(child,bool(reverse))
                score=price_key(dom,tuple(u for j,u in q.trace),seen)
                if score<cheapest_seen:
                    best,best_step=proposal,len(steps)
                    cheapest_seen=score
                fees.append(score)
            offers.append((j,x,*fees))
            savings.append(min(fees))
        # Keep a channel for missed opportunities in the behavior policy.
        # No validation outcome chooses the policy.
        if how==0:index=int(np.argmin(savings))
        elif how==1:index=int(rng.integers(len(actions)))
        elif how==2:index=min(range(len(actions)),key=lambda i:bound(actions[i][1]))
        else:
            scale=max(5.,.25*np.std(savings))
            index=int(np.argmin(np.asarray(savings)+scale*rng.gumbel(size=len(savings))))
        if chosen_start is None:chosen_start=min(savings)
        steps.append(dict(chosen=index,options=offers))
        state=actions[index][1]
    _,last=dom.solve(state)
    incurred=cost(state)
    require(price_key(dom,tuple(u for _,u in sorted(state.trace)),seen)==incurred,'reconstruction')
    checked=Instantiated.checked(dom.values,unpack(dom.key),best)
    require(cost(layout(dom,best))==cheapest_seen and checked.rule==unpack(dom.key),'best witness')
    return dict(key=dom.key.hex(),actions=steps,total=len(seen),start=chosen_start,final=incurred,
        local=local,best=cheapest_seen,best_step=best_step,program=best,completed=last,behavior=how)


def logged(a,row,v,p,index):
    h=cpu()
    records=[]
    for j,key in enumerate(p[:a.take]):
        dom=Domain.make(v,key)
        for k in range(a.repeats):
            rng=np.random.default_rng(a.seed+int(row['digest'][:12],16)+j*100000+k)
            data=episode(dom,rng,index+j+k,not a.fast)
            records.append(data)
    return dict(parent=row['digest'],index=index,family=row['family'],width=row['width'],records=records,
                cpu=cpu()-h)


def stats(item,d):
    d.update(origins=1,cpu=item['cpu'])
    for t in item['records']:
        offers=[len(x['options']) for x in t['actions']]
        d.update(games=1,steps=len(offers),offers=sum(offers),states=t['total'],helped=t['local']>t['best'],
                 origin=t['local'],after=t['best'],points=t['local']-t['best'],end=t['final'])


def generate(a):
    src=training(a.src,a.book,a.n)
    plan=dict(code=code(),book=sha(raw(read(a.book))),take=a.take,repeats=a.repeats,
              fast=a.fast,seed=a.seed)
    db=db_open(a.out,plan)
    print('setup',sha(raw(plan)),flush=True)
    d=Counter()
    for i in range(a.start,a.n,a.step):
        r,v,p=src[i]
        key=(r['digest'],'train',i)
        row=fetch(db,key)
        if row is None:
            row=logged(a,r,v,p,i)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(row),5)))
        require(row['parent']==r['digest'] and row['index']==i and
                [t['key'] for t in row['records']]==[k.hex() for k in p[:a.take] for _ in range(a.repeats)],
                'changed teacher')
        stats(row,d)
        if d['origins']<3 or d['origins']%16==0:print(i,dict(d),resource.getrusage(0).ru_maxrss,flush=True)
    print('complete',dict(d),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','out'):p.add_argument(k,type=Path)
    p.add_argument('--fast',action='store_true')
    for k,v in dict(n=256,start=0,step=1,take=3,repeats=1,seed=319).items():
        p.add_argument('--'+k,type=int,default=v)
    generate(p.parse_args())

