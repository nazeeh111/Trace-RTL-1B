"""Apply the mapping oracle to frozen programs after a blind construction run."""
from lookahead import (Task,Relation,load,restore,sha,raw,json,library,require,
            db_open,options,static,direct,stamp,measure,equivalence,Counter,fetch,
            time,cpu,zlib,Path,report,status,argparse,resource,code as author)


def code():return sha(Path(__file__).read_bytes()+author().encode())


def read(d):return json.loads(d.execute('select config from header where idx=0').fetchone()[0])


def rebuild(r,src,lib,tree):
    require(src['parent']==r['digest'] and src['style']==options(r) and
            sha(raw(src['programs']))==src['seal'],'stale actions')
    task=Task(Relation(restore(r),src['style']),lib)
    pool={}
    for k,x in src['programs'].items():
        for u in x['attempts']:
            seq=u['path']
            if seq is None:
                require(k=='classic','unknown strategy')
                charge,b=static(task.rel,lib)
            else:_,b,charge,_=next(direct(task,[seq],r['width']))
            g=b.graph(r['width'],tree)
            h=sha(g.binary())
            require(h==u['graph'] and charge==u['cost'] and raw(g.score())==raw(u['score']),
                    'replay changed')
            pool[h]=g
    require(len(pool)==src['graphs'] and equivalence(r,pool)==src['nodes'],'execution')
    return pool


def run(a):
    b=load(a.book)
    lib=library()
    src=db_open(a.log)
    old=read(src)
    require(old['engine']==author() and old['inputs']==sha(raw(b)) and old['measure'] is None,
            'need blind rollout')
    d=db_open(a.out,dict(producer=old,version=code(),screen=stamp()))
    totals={k:Counter() for k in [*old['methods'],'cost']}
    charge=Counter()
    for i,r in enumerate(b['parts'][a.fold][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        key=r['digest'],a.fold,i
        q=fetch(src,key)
        require(q and q['parent']==key[0] and not q['labels'] and
                q['seal']==sha(raw(q['programs'])),'missing program '+str(i))
        z=fetch(d,key)
        if not z:
            w=time.monotonic()
            t=cpu()
            pool=rebuild(r,q,lib,old['tree'])
            replay=cpu()-t
            outcome=measure(pool)
            z=dict(parent=r['digest'],source=q['seal'],replay=replay,metrics=outcome,
                   cpu=cpu()-t,wall=time.monotonic()-w)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(z),4)))
        require(z['source']==q['seal'] and z['parent']==key[0] and
                   len(z['metrics'])==q['graphs'],'replay mismatch')
        q['labels']=z['metrics']
        report(q,totals)
        charge.update(n=1,cpu=z['cpu'],replay=z['replay'],wall=z['wall'])
        if charge['n'] in (1,4,16) or charge['n']%48==0:print(i,status(totals),dict(charge),flush=True)
    print('totals',status(totals),dict(charge),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','log','out'):p.add_argument(k,type=Path)
    p.add_argument('--fold',choices=['selection','train'],default='selection')
    for k,v in dict(start=0,end=96,lanes=1,lane=0).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

