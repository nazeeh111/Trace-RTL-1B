"""Checkpoint price-to-go for every valid group and orientation."""
from treeplex import (Instance,Search,library,code as search,require,program,Counter,
                     time,sha,raw,Path,np,analyze)
from fabricbook import load,reconstruct,code as generator
from interventions import db_open
import argparse,zlib,json,resource


def code():return sha(Path(__file__).read_bytes()+(search()+generator()).encode())


def instance(r):return Instance(r['d'],r['m'],reconstruct(r))


def calculate(row,lib):
    tick=time.process_time()
    c=instance(row)
    require(c.eligible,'teacher decomposition')
    teacher=Search(c,'exact',lib,7500000)
    best=teacher.solve()
    c.materialize(teacher.policy,lib)
    values={}
    for v,x in teacher.choices.items():
        perms=teacher.domains[v]
        values[v]=dict(groups=perms.tolist(),next=x.tolist(),depth=teacher.depth[v].tolist(),
                       values=teacher.cost[v].tolist())
    neutral=Search(c,'neutral',lib).solve()
    c.materialize(program(neutral['trace']),lib)
    local=Search(c,'myopic',lib,7500000).solve()
    require(best['cost']<=min(neutral['cost'],local['cost']),'missed reachable program')
    return dict(digest=row['digest'],exact=best,neutral=neutral,local=local,values=values,
                active=c.active,choices=len(c.splits),cpu=time.process_time()-tick)


def unpack(blob):return json.loads(zlib.decompress(blob))


def connect(book,path):
    return db_open(path,dict(manifest=sha(raw(book)),engine=code(),cost=sha(bytes(library().cost))))


def get(d,fold,i,row):
    v=d.execute('select parent,item from attempts where fold=? and idx=?',(fold,i)).fetchone()
    if not v:return None
    require(v[0]==row['digest'],'mismatched row')
    return unpack(v[1])


def run(a):
    lib=library()
    book=load(a.book)
    d=connect(book,a.db)
    for k in a.fold:
        count=Counter()
        for i,row in enumerate(book['parts'][k][:a.limit]):
            if i%a.lanes!=a.lane:continue
            q=get(d,k,i,row)
            if q is None:
                require(not a.check,'incomplete')
                q=calculate(row,lib)
                with d:d.execute('insert into attempts values(?,?,?,?)',
                                (row['digest'],k,i,zlib.compress(raw(q),3)))
            if a.check:
                trial=calculate(row,lib)
                for f in ('neutral','local','exact'):
                    require(trial[f]['trace']==q[f]['trace'],'trace')
                require(raw(q['values'])==raw(trial['values']),'value')
            count.update(n=1,cpu=q['cpu'],states=q['exact']['decisions'],trials=q['exact']['trials'],
                    exact=q['exact']['cost'],neutral=q['neutral']['cost'],local=q['local']['cost'],
                    gain=int(q['exact']['cost']<q['neutral']['cost']))
            if count['n'] in (1,10,50) or count['n']%250==0:print(k,i,dict(count),flush=True)
        print('finished',k,dict(count),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('db',type=Path)
    p.add_argument('--fold',nargs='+',choices=['train','selection'],default=['train','selection'])
    p.add_argument('--check',action='store_true')
    p.add_argument('--limit',type=int)
    p.add_argument('--lanes',type=int,default=1)
    p.add_argument('--lane',type=int,default=0)
    run(p.parse_args())
