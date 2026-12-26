"""Simulate the consequences of nonlinear switch permutations before learning.

Each parent, pivot and perturbation seed has its own trace. Record the
ancestry and provisional implementation price of all novel assignments.
The target is a full binary completion. Later remapping is never inferred
from this score. The held-out transfer data are not opened here.
"""
from swap_eval import simulate,compare,code as evaluation,np,Path,sha,check,time
from tablegen import read,restore,raw
from collect_bus import open_db,dump,fetch,cpu
from collections import Counter
from itertools import permutations
import random
import argparse


def version():return sha(Path(__file__).read_bytes()+evaluation().encode())


def seeds(m):
    base=tuple(range(m))
    moves=[base]
    for p in (1<<i for i in range(m.bit_length()-1)):
        moves.append(tuple(i^p for i in base))
    moves.append(base[::-1])
    for offset in [1,-1,3,-3,5,-5]:moves.append(tuple((i+offset)%m for i in base))
    moves.append(tuple(i^(i>>1) for i in base))
    moves.append(tuple(((i&1)*(m//2))+(i>>1) for i in base))
    return list(dict.fromkeys(moves))


def mutate(rng,p):
    q=list(p)
    m=len(q)
    power=m.bit_length()-1
    action=rng.randrange(10)
    if action<3:
        a,b=rng.sample(range(m),2)
        q[a],q[b]=q[b],q[a]
    elif action<5:
        bit=1<<rng.randrange(power)
        index=rng.randrange(m)&~bit
        q[index],q[index|bit]=q[index|bit],q[index]
    elif action<7:
        length=1<<rng.randrange(1,power+1)
        start=rng.randrange(m//length)*length
        change=1<<rng.randrange(length.bit_length()-1)
        for i in range(start,start+length):q[i]=p[i^change]
    elif action<9 and power>1:
        a,b=rng.sample(range(power),2)
        for i in range(m):q[i]=p[i^(((i>>a)&1)<<b)]
    else:
        length=1<<rng.randrange(1,power+1)
        i=rng.randrange(m//length)*length
        j=i+length
        off=rng.randrange(1,length)
        q[i:j]=q[i+off:j]+q[i:i+off]
    return tuple(q)


def sample(t,pivot,seed,count=64,allow_uphill=True,prior=None):
    m=len(t.data)//2
    check(2<=m<=64 and m&(m-1)==0 and 12<=count<=4096,'budget')
    rng=random.Random('permutation-search/%s/%d/%d'%(t.digest(),pivot,seed))
    choices={}
    records=[]
    ranked=[]
    def batch(moves):
        novel=[]
        for p,origin in moves:
            if p in choices:continue
            choices[p]=len(choices)
            novel.append((p,origin))
            if len(choices)>=count:break
        if not novel:return
        values=simulate(t,pivot,[p for p,_ in novel])
        for (p,origin),costs in zip(novel,values.tolist(),strict=True):
            idx=len(records)
            score=costs[4]
            uphill=origin>=0 and records[origin]['costs'][4]<score
            holds=uphill or (origin>=0 and records[origin]['barrier'])
            records.append(dict(perm=p,parent=origin,costs=costs,barrier=holds))
            if allow_uphill or not uphill:ranked.append((score,idx))
        ranked.sort()
    fixed=seeds(m)
    if prior is not None:
        # Insert the model's proposal directly after the original order.
        # Charge the proposal against the same evaluation count.
        fixed.insert(1,tuple(map(int,prior)))
    batch([(p,-1) for p in fixed])
    prefix=len(records)
    if m<=4 and len(records)<count:
        batch([(p,-1) for p in permutations(range(m))])
    while len(records)<count and m>4:
        top=ranked[:max(1,min(8,len(ranked)//2))]
        sources=list(top)
        if allow_uphill:sources.extend(ranked[-min(3,len(ranked)):])
        given=len(records)
        moves=[]
        for j in range(32):
            if j%3==0:idx=top[0][1]
            elif j%3==1:idx=rng.choice(top)[1]
            else:idx=rng.choice(sources)[1]
            moves.append((mutate(rng,records[idx]['perm']),idx))
        batch(moves[:16])
        if given==len(records):batch(moves[16:])
        if given==len(records):
            batch([(tuple(rng.sample(range(m),m)),-1) for _ in range(4)])
            if given==len(records):break
    winner=ranked[0][1]
    check(len(records)==len(choices) and records[0]['perm']==tuple(range(m)),'incomplete')
    return dict(records=records,index=winner,fixed=prefix)


def settings(book,seed,count):
    return dict(book=sha(raw(book)),revision=version(),seed=seed,count=count)


def collect(a):
    book=read(a.book)
    db=open_db(a.db,settings(book,a.seed,a.count))
    check(0<=a.lane<a.lanes and a.limit>0,'lane settings')
    stats=Counter()
    start=cpu()
    wall=time.monotonic()
    for j,r in enumerate(book['parts'][a.part][:a.limit]):
        if j%a.lanes!=a.lane or fetch(db,r):continue
        t=restore(r)
        tick=cpu()
        labels=[]
        for pivot in range(t.selectors):
            row=sample(t,pivot,a.seed,a.count)
            entries=row['records']
            best=entries[row['index']]
            row['graph']=compare(t,pivot,best['perm'],False,best['costs'])
            q=best['costs'][4]
            first=entries[0]['costs'][4]
            early=min(e['costs'][4] for e in entries[:row['fixed']])
            stats.update(cases=1,trials=len(entries),improved=int(q<first),new=int(q<early),
                         passed=int(best['barrier']),original=first,final=q,early=early)
            labels.append(row)
        item=dict(record=r,search=labels,elapsed=cpu()-tick)
        with db:db.execute('insert into trials values(?,?,?,?)',(r['hash'],a.part,j,dump(item)))
        stats.update(parents=1)
        if stats['parents']%25==0:
            print(a.part,j,dict(stats),round(cpu()-start,3),round(time.monotonic()-wall,3),flush=True)
    print(a.part,dict(stats),cpu()-start,time.monotonic()-wall)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','db'):p.add_argument(k,type=Path)
    p.add_argument('--part',choices=['train','selection'],default='train')
    for k,v in dict(count=96,seed=725,limit=1392,lane=0,lanes=1).items():
        p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())
