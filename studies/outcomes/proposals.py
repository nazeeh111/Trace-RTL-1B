"""Train from mapped consequences of choices made by the sparse decoder.

A data bit varies independently in each column. Programming bits are
constant across the columns. Keep the nontrivial roots on each column.
Compare the same legal solution in isolation and after replication with
the programming wires tied together. The full relation is checked over
the original row domain before prices are considered. The independent
mapper checks the entire implementation on free binary inputs too.
These tasks come only from the V3 training archive.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
LIVE=STUDY/'liveness'
sys.path.insert(0,str(LIVE))
from exact import (accelerated,server,torch,sha,raw,check,json,code as runtime)
from samples import stages,read_rows,task
from policybeam import (Problem,Solution,search,np,Counter,defaultdict,step,map_all,replay,
                        code as generator)
from survival import frontier
sys.path.append(str(STUDY.parent/'forge'/'order'))
from map_cost import measured,stamp,Graph,cpu
import zlib
import sqlite3
import resource
import argparse
import os
import time
import shutil
from types import SimpleNamespace

BASE=LIVE/'results'/'v3'


def code():return sha(Path(__file__).read_bytes()+(runtime()+generator()+stamp()).encode())


def freeze():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def model(root,mode='current',cache=128):
    return server.model(SimpleNamespace(file=BASE,shards=root,writer=mode,precision='int8',cache=cache))


def checked_source(source):
    d=sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True)
    cfg=json.loads((BASE/'coverage.json').read_bytes())['config']['routing']
    check(stages(d)==cfg,'wrong source archive')
    return d,cfg


def relevant(v):
    xs,y,axis,pos,width,_,_=v
    if pos!=0 or not 3<=width<=10 or len(xs)<3:return False
    m=y[0]|y[1]|y[2]|y[3]
    row=m//15
    return not m%15 and not m&(m+1) and xs[:2]==axis==[10*row,12*row] and all(
         not ((q^(q>>1))&(7*row)) for q in xs[2:])


def sample(d,i,take,seed):
    rows=d.execute('select digest,body from records where i=? order by part,n',(i,))
    pool=[x for k,x in read_rows(rows) if relevant(x)]
    order=sorted(pool,key=lambda x:sha(raw([seed,x[:2]])))
    return order[:take]


def graph(n,solution,width):
    check(n>=3 and width>=1,'operand dimensions')
    b=Graph(2*width+n-2)
    shared=[2*i for i in range(2*width+1,b.n+1)]
    ys=[]
    for j in range(width):
        out=solution.emit(b,[4*j+2,4*j+4,*shared])
        # Constants, duplicate outputs and positive bare inputs require
        # no cell in this local objective. Inverted leaves still count.
        ys.extend(v for v in out if v>1 and (v%2 or v//2>b.n))
    b.out=list(dict.fromkeys(ys))
    return b.prune() if b.out else None


def portable(v):return [v.gates,v.roots]


def solution(z):return Solution(tuple(map(tuple,z[0])),tuple(z[1]))


def verify_word(p,w,axes):
    check(w.prune(len(p.inputs))==w and w.verify(p)==w,'unverified witness')
    # Independent bit-by-bit check of each legal row.
    for i in range(p.mask.bit_length()):
        values=[int((x>>i)&1) for x in p.inputs]
        for l,r,k in w.gates:
            a,b=values[l],values[r]
            values.append(a^b if k==4 else (a^(k&1))&(b^(k>>1)))
        u,v=tuple((values[r>>1] if r>=0 else 0)^(r&1) for r in w.roots)
        check((p.allowed[u+2*v]>>i)&1,'violated instruction')
    check(tuple(p.inputs[:2])==tuple(axes),'wrong varying operands')


def prices(graphs,batch):
    output={}
    keys=sorted(graphs)
    for i in range(0,len(keys),batch):
        part=keys[i:i+batch]
        values=measured([graphs[h] for h in part])
        for h,(area,slack,net) in zip(part,values,strict=True):
            check(area>0 and -100<slack<=2 and len(net)==64,'bad price')
            output[h]=[area,slack,net]
    return output


def nominate(p,group,sample,extra):
    top=group[:sample]
    # Prefer some diversity in signed gate patterns, including XORs,
    # among the extra candidates. No implementation observations.
    if extra and len(group)>sample:
        others=group[sample:]
        def ranks(z):
            seen={v for x in top for v in x.gates}
            return (len(set(z.gates)-seen),-len(z.gates))
        for j in range(min(extra,len(others))):
            k=max(range(len(others)),key=lambda i:ranks(others[i]))
            top.append(others.pop(k))
    return top


def collect(pairs,offers,items,widths,a):
    graphs={}
    subjects=[]
    bundles=[]
    for (p,cap),pool,example in zip(pairs,offers,items,strict=True):
        witness=nominate(p,list(pool),a.top,a.distinct)
        charges=map_all([(len(p.inputs),z) for z in witness]) if witness else ()
        book=[]
        for v,cost in zip(witness,charges,strict=True):
            verify_word(p,v,example[2])
            price=replay(p,v,cost)
            record=dict(solution=portable(v),charge=price,graphs=[])
            for w in widths:
                g=graph(len(p.inputs),v,w)
                key=sha(g.binary()) if g else None
                if g:graphs[key]=g
                record['graphs'].append(key)
            book.append(record)
        subjects.append(dict(profile=example,offers=len(pool),kept=book))
    t=cpu()
    labels=prices(graphs,a.batch)
    paid=cpu()-t
    return subjects,labels,paid


def one(i,actor,items,a):
    t=cpu()
    issues=[(task(v)[1],a.limit) for v in items]
    if not issues:return dict(i=i,rows=[],metrics={},stats={},map_s=0.,search_s=0.,cpu=cpu()-t)
    with accelerated():out,n,stats=search(issues,actor,a.beam,a.extra)
    elapsed=cpu()-t
    examples,measurements,mapping=collect(issues,out,items,a.widths,a)
    return dict(i=i,rows=examples,metrics=measurements,stats=dict(stats),map_s=mapping,
                search_s=elapsed,cpu=cpu()-t)


def create(path,setup):
    con=sqlite3.connect(path,timeout=90.)
    with con:
        con.executescript('create table if not exists settings(i integer primary key,stamp blob);'
                          'create table if not exists batches(i integer primary key,hash text,payload blob);')
        con.execute('insert or ignore into settings values(0,?)',(raw(setup),))
    check(con.execute('select stamp from settings where i=0').fetchone()[0]==raw(setup),'archive mismatch')
    return con


def read(d,i):
    row=d.execute('select hash,payload from batches where i=?',(i,)).fetchone()
    if not row:return None
    h,payload=row
    check(h==sha(payload),'corrupt batch')
    return json.loads(zlib.decompress(payload))


def commit(d,i,r):
    payload=zlib.compress(raw(r),4)
    with d:d.execute('insert into batches values(?,?,?)',(i,sha(payload),payload))


def value(result,v,q):
    key=v['graphs'][q]
    return result['metrics'][key][:2] if key else (0.,2.)


def update(table,r,a):
    table.update(batches=1,graphs=len(r['metrics']),cpu=r['cpu'],map=r['map_s'],search=r['search_s'])
    for item in r['rows']:
        offers=item['kept']
        table.update(tasks=1,choices=len(offers),solved=int(bool(offers)),paired=int(len(offers)>1))
        if not offers:continue
        old=int(np.argmin([v['charge'] for v in offers]))
        for j,w in enumerate(a.widths):
            values=[value(r,v,j) for v in offers]
            check(min(y for x,y in values)>=0,'late implementation')
            costs=[x for x,y in values]
            table.update({f'lower{w}':int(min(costs)<costs[old]),f'wider{w}':int(min(costs)<max(costs)),
                        f'points{w}':costs[old]-min(costs),f'area{w}':costs[old]})
        if len(a.widths)>1:
            orders=[set(np.where(np.array(c)==min(c))[0].tolist()) for c in
                    [[value(r,v,j)[0] for v in offers] for j in range(len(a.widths))]]
            table.update(flip=int(not set.intersection(*orders)))


def tools():
    out={}
    for k in ('yosys','yosys-abc','sta'):
        out[k]=sha(Path(shutil.which(k)).read_bytes())
    out['lib']=sha(Path(os.environ['LIB']).read_bytes())
    return out


def run(a):
    freeze()
    t=cpu()
    d,cfg=checked_source(a.source)
    actor=model(a.parts)
    params={k:v for k,v in vars(a).items() if k not in ('start','stop','step') and not isinstance(v,Path)}
    setup=dict(version=code(),source=cfg,model=actor.model.metadata,settings=params,tools=tools())
    target=create(a.out,setup)
    chunk=cfg['source']['chunk']
    check(0<=a.start<a.stop<=cfg['source']['end'] and a.start%chunk==0 and a.stop%chunk==0
        and a.step>0 and a.step%chunk==0 and a.widths[0]==1,'scope')
    print('configuration',sha(raw(setup)),round(cpu()-t,3),flush=True)
    table=Counter()
    for i in range(a.start,a.stop,a.step):
        items=sample(d,i,a.take,a.seed)
        r=read(target,i)
        if r is None:
            r=one(i,actor,items,a)
            commit(target,i,r)
        check(r['i']==i and raw(items)==raw([z['profile'] for z in r['rows']]),'programs')
        update(table,r,a)
        print(i,{k:round(x,5) for k,x in table.items()},round(cpu()-t,3),
            resource.getrusage(0).ru_maxrss,flush=True)
    print('done',len(actor.model.visits),dict(actor.stats),dict(table),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','parts','out'):p.add_argument(k,type=Path)
    p.add_argument('--widths',type=int,nargs='+',default=[1,4])
    for k,v in dict(start=0,stop=1216,step=8,batch=48,beam=8,limit=10,extra=1,
               top=3,distinct=3,take=64,seed=2301).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
