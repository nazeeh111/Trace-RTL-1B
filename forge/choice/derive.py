"""Generate new Boolean programs at expensive multi-implementation cuts.

The mask arm explicitly requests a partial function underneath an AND.
The missing rows remain free until it is composed with its exact guard.
Only the recomposed function can join the target's SAT class.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass
from functools import lru_cache
from unify import Arena
from extract import flow
from build import Task,decode,verify,key

@lru_cache(None)
def axes(n):
    m=(1<<(1<<n))-1
    return m,tuple(m//((1<<(1<<j))+1)<<(1<<j) for j in range(n))

def cuts(pool,config,r,refs,limit,alt):
    inside=set()
    boundary={r}
    def priority(k):
        x,y,p=config[k]
        common=(x>>1 in boundary)+(y>>1 in boundary)
        value=pool.candidates[k][config[k]]
        free=value[0]/value[2] if alt else 1.
        return (common,refs[k]<=1,free,-refs[k],pool.level[k],-k)
    for step in range(28):
        options=[k for k in boundary if k in config]
        if not options:break
        k=max(options,key=priority)
        a,b,p=config[k]
        boundary.remove(k)
        inside.add(k)
        boundary.update(j for j in [a>>1,b>>1] if j not in inside)
        if len(boundary)>limit:break
        if len(boundary)>=3 and len(inside)>=3:
            yield (tuple(sorted(boundary)),tuple(sorted(inside)))

def solve_table(pool,config,r,leaves,inside):
    mask,terms=axes(len(leaves))
    table=dict(zip(leaves,terms))
    def val(x):
        j=x>>1
        if not j:return mask if x&1 else 0
        if j not in table:
            a,b,p=config[j]
            table[j]=(val(a)&val(b))^(mask if p else 0)
        return table[j]^(mask if x&1 else 0)
    y=val(r*2)
    return table,mask,y

def extend(pool,config,root,table,mask,refs,users,skip):
    """Find reusable non-fanins computed from this cut, at no truth-table risk."""
    active=list(table)
    pending=set()
    for j in active:
        if j not in skip:pending.update(users.get(j,()))
    for _ in range(3):
        fresh=set()
        for k in sorted(pending)[:196]:
            if k in table or k==root or k not in config:continue
            a,b,p=config[k]
            if a>>1 not in table or b>>1 not in table:continue
            if a>>1 in skip or b>>1 in skip:continue
            def read(x):return table[x>>1]^(mask if x&1 else 0)
            table[k]=(read(a)&read(b))^(mask if p else 0)
            fresh.update(users.get(k,()))
        if not fresh:break
        pending=fresh

@dataclass
class Query:
    root:int
    guard:int
    flip:int
    cols:tuple
    task:Task
    benefit:float
    span:int

def queries(pool,config,budget,learned=True,masked=True,cap=7):
    refs=Counter(v>>1 for v in pool.out)
    users=defaultdict(list)
    for j,(a,b,_) in config.items():
        refs[a>>1]+=1
        refs[b>>1]+=1
        for k in (a>>1,b>>1):users[k].append(j)
    def price(j):
        r=pool.candidates[j][config[j]]
        return r[0]/r[2] if learned else r[1]/r[2]
    def priority(j):return ((j in sinks)*1.3+price(j)+min(1,refs[j]*.06),pool.level[j],-j)
    sinks=set(v>>1 for v in pool.out)
    seen=set()
    todo=[]
    for root in sorted(config,key=priority,reverse=True)[:max(128,budget*4)]:
        opts=list(cuts(pool,config,root,refs,cap,learned))
        if not opts:continue
        # Alternate wide and intermediate reconvergence boundaries.
        keys=[len(opts)-1,len(opts)//2]
        a,b,p=config[root]
        for idx in dict.fromkeys(keys):
            leaves,inner=opts[idx]
            table,mask,y=solve_table(pool,config,root,leaves,inner)
            avoid={i for i in inner if i==root or refs[i]<2}
            extend(pool,config,root,table,mask,refs,users,avoid)
            value=sum(price(i) for i in avoid)
            terms=[k for k in table if k not in inner and k not in leaves]
            terms.extend(k for k in inner if k not in avoid)
            variants=[(1,0,y,mask)]
            if masked and len(inner)>=5:
                for u,v in [(a,b),(b,a)]:
                    col=table[u>>1]^(mask if u&1 else 0)
                    if mask.bit_count()*.2<=col.bit_count()<=mask.bit_count()*.82:
                        target=table[v>>1]^(mask if v&1 else 0)
                        variants.append((u,p,target&col,col))
            for guard,flip,goal,care in variants:
                if goal==0 or goal==care:continue
                inputs=[];columns=[];dup={0}
                def add(k):
                    word=table[k]&care
                    if key(word,care) in dup:return
                    dup.add(key(word,care))
                    columns.append(word);inputs.append(k*2)
                for k in leaves:add(k)
                if len(columns)<2:continue
                def quality(k):
                    common=key((table[k]&care)^goal,care).bit_count()
                    if common>care.bit_count()//2:common=care.bit_count()-common
                    return (k not in inner,refs[k]>1,-common,-pool.level[k],-k)
                for k in sorted(set(terms),key=quality,reverse=True):
                    if k==guard>>1 or k in (a>>1,b>>1):continue
                    add(k)
                    if len(inputs)==11:break
                span=len(avoid)-int(guard!=1)
                if span<2 or len(inputs)>11:continue
                identity=(root,guard,tuple(inputs))
                if identity in seen:continue
                seen.add(identity)
                task=Task(tuple(columns),goal,care,min(span,7))
                weight=(value+.25*len(inner)+.5*int(guard!=1))/(len(leaves)**.6)
                q=Query(root,guard,flip,tuple(inputs),task,weight,len(inner))
                todo.append(q)
    # Deduplicate tasks before spending neural inference. One predicted
    # program can serve a full word or a collection of distant output cones.
    groups=defaultdict(list)
    for q in todo:groups[q.task].append(q)
    scores={t:sum(q.benefit for q in rows)/len(rows)**.42 for t,rows in groups.items()}
    order=sorted(groups,key=lambda t:-scores[t])[:budget]
    return [(t,groups[t]) for t in order]

def realize(pool,q,answer,label):
    program,out,flip=answer
    live=list(q.cols)
    before=len(pool.candidates[q.root])
    def gate(a,b,cost=.715):
        x=pool.make(a,b)
        pool.record(x,a,b,label,0,cost,cost)
        return x
    for i,j,op in program:
        a,b=live[i],live[j]
        if op==4:
            v=gate(gate(a,b,.22)^1,gate(a^1,b^1,.22)^1,1.15)
        else:v=gate(a^(op&1),b^(op>>1))
        live.append(v)
    ans=(0 if out<0 else live[out])^flip
    if q.guard!=1:ans=gate(q.guard,ans)^q.flip
    if ans!=2*q.root:
        if not pool.equal(ans,2*q.root,1300):return 'unproved'
        for (a,b,p),r in list(pool.candidates[ans>>1].items()):
            pool.record((2*q.root)^(ans&1)^p,a,b,label,r[4],r[0]/r[2],r[1]/r[2])
    if len(pool.candidates[q.root])>before:return 'alternative'
    return 'duplicate'

def derive(pool,net,amount=160,beam=5,price='typed',masked=True,config=None):
    if config is None:config=flow(pool,price)
    pairs=queries(pool,config,amount,learned=isinstance(price,float),masked=masked)
    stats=Counter()
    stats['unique']=len(pairs)
    stats['sites']=sum(len(q) for t,q in pairs)
    previous=sum(map(len,pool.candidates.values()))
    total=0
    for begin in range(0,len(pairs),80):
        chunk=pairs[begin:begin+80]
        answers,n=decode([t for t,rows in chunk],net,beam,seed=117+begin)
        total+=n
        for sol,(task,rows) in zip(answers,chunk):
            if sol is None:continue
            if not verify(task,sol):raise ArithmeticError('local program failed verification')
            stats['solved']+=1
            for case in rows:
                outcome=realize(pool,case,sol,'synthesized')
                stats[outcome]+=1
                if case.guard!=1:stats['partial_'+outcome]+=1
                if len(pool.witnesses)>=64:pool.enrich()
    stats['states']=total
    stats['inserted']=sum(map(len,pool.candidates.values()))-previous
    pool.enrich()
    return dict(stats)
