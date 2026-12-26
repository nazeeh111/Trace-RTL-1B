"""Let a network change the row wiring upstream of the same dynamic solver.

One bipartite assignment per pivot. Each method gets one downstream
implementation slot. Report all cases including fallbacks. No test RTL.
"""
from transport import (Path,sha,check,file_sha,construct,torch,restore,observe,
                       block,assign,raw,np,code,layout)
from tablegen import read,write,restore as source
from routing import verify,emit
from oracle import DP,trace
from bijection import edges,weights,replay
from link_policy import scores,restore as link
from collect_bus import measured,fetch,cpu,cfg,open_db,dump,load
from alternatives import summary,risk
from itertools import islice
from collections import Counter
import argparse
import time


def version():return sha(Path(__file__).read_bytes()+code().encode())


@torch.no_grad()
def predict(policy,t,shuffle=False):
    k=t.selectors
    if isinstance(policy,str):
        if policy=='identity':return [np.arange(len(t.data)//2)]*k
        if policy=='xor':
            # One bit of inexpensive recoding, chosen by common data.
            choices=[]
            for j in range(k):
                a,b=layout(k,1<<j,0)[2].T
                p=np.arange(len(a))
                x=t.data[a]
                choices.append(min([p^(1<<i) for i in range(k-1)],
                                 key=lambda v:int(np.sum(x!=t.data[b[v]]))))
            return choices
        if policy=='random':
            gen=np.random.default_rng(3131)
            return [gen.permutation(len(t.data)//2) for _ in range(k)]
    if isinstance(policy,(str,tuple)):
        mat=scores(policy[0] if isinstance(policy,tuple) else policy,t.data)
        result=[weights(edges(t,mat,j),0.) for j in range(k)]
    else:
        # Keep INT8 activation calibration local to one switch.
        obs=observe(t.data)
        result=[policy(torch.from_numpy(block(t,obs,j)[None]))[0].numpy() for j in range(k)]
    if shuffle:
        p=np.random.default_rng(317).permutation(len(result[0]))
        result=[a[p][:,p] for a in result]
    check(np.isfinite(result).all(),'nonfinite matching')
    return [assign(v) for v in result]


def build(t,policy,*,shuffle=False,slot=1):
    plans=[]
    if isinstance(policy,str) and policy in ('axis','recode'):
        x=sorted(trace(t.data,policy=='recode')[0])
        for value,steps in x[:slot]:
            h=verify(t,emit(t,steps))
            plans.append((h,dict(steps=steps),value))
    else:
        base=DP(t.data).best[1]
        g=verify(t,emit(t,base))
        plans.append((g,dict(steps=base),risk(summary(g))))
        if t.selectors>1:
            for pivot,perm in enumerate(predict(policy,t,shuffle)):
                h,recipe=construct(t,pivot,perm)
                plans.append((h,recipe,risk(summary(h))))
    result={}
    for g,plan,cost in plans:
        mark=sha(g.binary())
        if mark in result:continue
        result[mark]=(g,dict(graph=mark,plan=plan,cost=cost,profile=summary(g)))
    return sorted(result.values(),key=lambda x:x[1]['cost'])[:slot],len(result)


def reconstruct(t,item):
    p=item['plan']
    g=verify(t,emit(t,p['steps'])) if 'steps' in p else replay(t,p)
    check(item['graph']==sha(g.binary()) and item['profile']==summary(g),'plan replay')
    return g


def run_one(t,portfolio,slot,archive):
    clocks={}
    pool={}
    records={}
    for tag,(policy,shuffled) in portfolio.items():
        start=cpu()
        opts,n=build(t,policy,shuffle=shuffled,slot=slot)
        clocks[tag]=dict(seconds=cpu()-start,unique=n)
        for g,d in opts:
            pool[d['graph']]=g
            records.setdefault(tag,[]).append(d)
    # Only now expose the outcomes, including any previous measurements.
    cache={a['graph']:a['mapped'] for a in archive}
    pending=[k for k in pool if k not in cache]
    ids=iter(pending)
    tick=cpu()
    while group:=list(islice(ids,max(1,min(12,768//t.width)))):
        for h,triple in zip(group,measured([pool[z] for z in group]),strict=True):
            area,slack,digest=triple
            check(area>0 and -100<slack<=2 and len(digest)==64,'implementation')
            cache[h]=triple
    for tag,x in records.items():
        for q in x:q['mapped']=cache[q['graph']]
    return dict(arms=records,costs=clocks,maps=len(pending),total=len(pool),cpu=cpu()-tick)


def compare(rows,count,against):
    out={}
    for row in rows:
        def outcome(label):
            return min((q['mapped'][0] for q in row['arms'][label][:count] if q['mapped'][1]>=0),
                       default=float('inf'))
        ref=outcome('axis')
        b=min(outcome(against),ref)
        for tag,x in row['arms'].items():
            t=out.setdefault(tag,Counter())
            v=outcome(tag)
            t.update(cases=1,late=int(not np.isfinite(v)),seconds=row['costs'][tag]['seconds'],
                     selected=int('pivot' in x[0]['plan']))
            if not np.isfinite(ref):
                t.update(missing=1)
                continue
            y=min(ref,v)
            t.update(win=int(y<b),loss=int(y>b),gain=1-y/ref,vs=1-y/b,
                     signed=(1-v/ref if np.isfinite(v) else 0.))
    return {k:dict(v) for k,v in out.items()}


def run(a):
    torch.set_num_threads(1)
    book=read(a.book)
    portfolio={key:(key,False) for key in 'axis recode identity xor distance size reuse random'.split()}
    metadata={}
    for seq,ctrl in [(a.model,False),(a.link,True)]:
        for val in seq:
            tag,name=val.split('=')
            path=Path(name)
            net,meta=(link if ctrl else restore)(path)
            check(tag.isidentifier() and tag not in portfolio,'bad label')
            metadata[tag]=dict(hash=file_sha(path),link=ctrl)
            entry=(net,) if ctrl else net
            portfolio[tag]=(entry,False)
            if tag==a.shuffle:portfolio[tag+'_shuffle']=(entry,True)
    spec=dict(impl=cfg(book),code=version(),slot=a.slot,hashes=metadata,arms=list(portfolio))
    data={}
    if a.cache:
        prev=read(a.cache)
        data={x['record']['hash']:list(x['impl'].values()) for x in prev['rows']}
    db=open_db(a.db,spec)
    begin=cpu()
    records=book['parts']['selection'][:a.limit]
    group=[]
    for i,r in enumerate(records):
        row=fetch(db,r)
        if row is None:
            if i%a.lanes!=a.lane:continue
            t=source(r)
            row=dict(record=r,**run_one(t,portfolio,a.slot,data.get(r['hash'],[])))
            with db:db.execute('insert into trials values(?,?,?,?)',(r['hash'],'selection',i,dump(row)))
        check(r==row['record'] and set(row['arms'])==set(portfolio),'coverage')
        if a.verify:
            t=source(r)
            for arm in row['arms'].values():
                for item in arm:reconstruct(t,item)
        group.append(row)
        if i<2 or (i//a.lanes+1)%10==0:
            print(i,r['family'],row['maps'],row['total'],round(cpu()-begin,2),
                 {k:round(v[0]['mapped'][0],2) for k,v in row['arms'].items()},flush=True)
    results={}
    for limit in sorted({1,a.slot}):
        summary=compare(group,limit,'recode')
        results[str(limit)]=summary
        for tag,d in summary.items():
            n=d['cases']
            print(limit,tag,n,d['selected'],d['win'],d['loss'],*(round(d[k]/n,5) for k in ('gain','vs','signed')),
                  round(d['seconds'],3),flush=True)
    if a.out:
        check(len(records)==len(group),'results incomplete')
        write(a.out,dict(rows=group,spec=spec,results=results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','db'):p.add_argument(k,type=Path)
    for k in ('model','link'):p.add_argument('--'+k,nargs='*',default=[])
    p.add_argument('--shuffle',default='full')
    for k in ('cache','out'):p.add_argument('--'+k,type=Path)
    p.add_argument('--verify',action='store_true')
    for k,d in dict(limit=140,slot=1,lanes=1,lane=0).items():p.add_argument('--'+k,type=int,default=d)
    run(p.parse_args())

