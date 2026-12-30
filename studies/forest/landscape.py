"""Price a solver's discarded completions on the internal diagnostics.

The unpriced pools contain no metrics, only legal circuits and the
conventional solver's proposal indices. A separate executable stage
maps every *distinct* submitted implementation irrespective of ranking.
Each measured pool is an analysis tool, never a runtime search oracle.
"""
from terminals import (argparse,Path,sys,check,read,create,commit,sha,raw,json,cpu,freeze,
         expanded,resource,Counter,Settings,empty,task,search,solution,portable,
         graph,verify_word,prices,tools,code as engine)
from teaching import open_source
from proposals import sample,checked_source
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+engine().encode())


def make(items,cfg):
    requests=[(task(x)[1],cfg['steps']) for x in items]
    settings=Settings(cfg['width'],0,0,0,0,(0,1))
    pools,default,n,stats=search(requests,settings,None,empty(),cfg['slots'])
    rows=[]
    for (p,_),v,d,ref,z in zip(requests,items,n,default,pools,strict=True):
        check(set(ref)<=set(z) and len(z)==len(set(z)),'bad terminal set')
        for q in z:verify_word(p,q,v[2])
        rows.append(dict(profile=v,programs=[portable(q) for q in z],
                        baseline=[z.index(q) for q in ref],expanded=d))
    return rows,stats


def collect(a):
    freeze()
    t=cpu()
    d,cfg=checked_source(a.archive)
    check(1<=a.take<=64 and 1<=a.slots<=512 and 1<=a.width<=64,'limits')
    setting=dict(start=1024,stop=1216,step=8,width=a.width,slots=a.slots,steps=10,take=a.take,seed=a.seed)
    meta=dict(code=code(),settings=setting,archive=cfg)
    db=create(a.out,meta)
    tally=Counter()
    for i in range(1024,1216,8):
        items=sample(d,i,a.take,a.seed)
        r=read(db,i)
        if r is None:
            begin=cpu()
            rows,stats=make(items,setting)
            r=dict(i=i,rows=rows,stats=stats,cpu=cpu()-begin)
            commit(db,i,r)
        check(r['i']==i and raw([row['profile'] for row in r['rows']])==raw(items),'different tasks')
        tally.update(r['stats'])
        tally.update(total=r['cpu'])
        print(i,{k:round(v,4) for k,v in tally.items()},round(cpu()-t,3),flush=True)


def materialize(r,width):
    graphs={}
    rows=[]
    for book in r['rows']:
        p=task(book['profile'])[1]
        choices=[]
        for code in book['programs']:
            z=solution(code).verify(p)
            g=graph(len(p.inputs),z,width)
            if g:
                key=sha(g.binary())
                graphs[key]=g
            else:key=None
            choices.append(key)
        rows.append(choices)
    return rows,graphs


def measure(a):
    freeze()
    t=cpu()
    db,header=open_source(a.pool)
    check(header['code']==code() and 0<=a.shard<a.stride<=24 and a.copies in (1,4),'source')
    cfg=dict(code=code(),pool=sha(raw(header)),technology=tools(),batch=48,copies=a.copies)
    dst=create(a.out,cfg)
    tally=Counter()
    for i in range(1024+8*a.shard,1216,8*a.stride):
        r=read(db,i)
        check(r is not None and r['i']==i,'incomplete pool')
        source=sha(raw(r['rows']))
        z=read(dst,i)
        if z is None:
            t0=cpu()
            ids,graphs=materialize(r,a.copies)
            values={}
            # Groups of 48 amortize overhead. Persist each completed
            # mapping in a temporary table for exact restart.
            with dst:
                dst.execute('create table if not exists partial(i int,k int,digest text,body blob,'
                         'primary key(i,k))')
            order=sorted(graphs)
            seconds=0.
            for k in range(0,len(order),cfg['batch']):
                keys=order[k:k+cfg['batch']]
                p=dst.execute('select digest,body from partial where i=? and k=?',(i,k)).fetchone()
                if p:
                    h,b=p
                    check(sha(b)==h,'invalid partial')
                    state=json.loads(b)
                else:
                    start=cpu()
                    result=prices({key:graphs[key] for key in keys},cfg['batch'])
                    state=dict(source=source,prices=result,cpu=cpu()-start)
                    b=raw(state)
                    with dst:dst.execute('insert into partial values(?,?,?,?)',(i,k,sha(b),b))
                check(state['source']==source and sorted(state['prices'])==keys,'partial changed')
                values.update(state['prices'])
                seconds+=state['cpu']
                if not k%384:print('measure',i,k,len(order),round(seconds,3),flush=True)
            z=dict(i=i,source=source,ids=ids,metrics=values,measure=seconds,executed=cpu()-t0)
            commit(dst,i,z)
        check(z['source']==source,'different candidates')
        with dst:
            dst.execute('delete from partial where i=?',(i,))
        tally.update(queries=len(z['ids']),circuits=sum(map(len,z['ids'])),
                measurements=len(z['metrics']),paid=z['measure'])
        print(i,dict(tally),round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('collect')
    q.add_argument('archive',type=Path)
    for k,v in dict(width=64,slots=128,take=16,seed=6703).items():
        q.add_argument('--'+k,type=int,default=v)
    r=sub.add_parser('measure')
    r.add_argument('pool',type=Path)
    for k,v in dict(shard=0,stride=1,copies=4).items():r.add_argument('--'+k,type=int,default=v)
    for arg in (q,r):arg.add_argument('out',type=Path)
    a=p.parse_args()
    (collect if a.cmd=='collect' else measure)(a)
