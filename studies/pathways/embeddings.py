"""Batch V4 projections by routed expert, retaining stable row alignment.

The cached expert number comes from the guarded teaching archive. It is
an optional scheduling hint only. Check it against an actual dispatch
of every example during extraction. This avoids repeatedly reading the
same expert for small scattered samples. No target changes assignment.
"""
from contextual import (Path,sha,raw,check,task,np,cpu,resource,Counter,defaultdict,
   freeze,Problem,argparse,json,sqlite3,zlib,initialize,obtain,digest,torch,io,
   prepared,network,contextual,decode,blocks)
from circuits import open_source,digest_db,STUDY
import contextual as simple


def code():return sha(Path(__file__).read_bytes()+simple.code().encode())


def accepted(settings):
    return settings['source'] in (code(),simple.code())


def routes(path):
    d,meta=open_source(path)
    check(digest_db(d,1024)==json.loads((STUDY/'outcomes/results/full87/job.json').read_bytes())['corpus'],
          'router hints')
    out={}
    for h,b in d.execute('select digest,body from records where i<1024 order by i,part,n'):
        check(h==sha(b),'changed router record')
        for k,row in json.loads(zlib.decompress(b)):
            sig=row[-1]
            check(out.setdefault(sig,k)==k,'ambiguous routing hint')
    d.close()
    return out


def packets(pending,index,actor,audit):
    if not pending:return
    n=len(pending[0][1][0][1][3])
    catalog=[r for _,v in pending for r in v]
    grouped=defaultdict(list)
    for j,(_,row) in enumerate(catalog):grouped[index[row[0]]].append(j)
    b=len(catalog)
    features=np.empty((b,2*n,48),dtype='<f2')
    ranks=np.empty((b,10*n*(n-1)),dtype='<i2')
    route=np.zeros(b,dtype='<i2')
    calls=np.zeros(b,dtype='<i4')
    for expert,ids in sorted(grouped.items()):
        for j in range(0,len(ids),64):
            seq=ids[j:j+64]
            x=[task(catalog[q][1][3:5])[1] for q in seq]
            score,z,r=contextual(x,actor,audit and j==0 and len(ids)>=64)
            check((r==expert).all(),'unexpected route')
            ranks[seq]=score
            route[seq]=r
            features[seq]=z
            calls[seq[0]]=1
    if audit:
        # Recheck one mixed batch per chunk to exercise reassembly across
        # expert and storage boundaries. Group sizes may differ in fp32.
        ix=np.unique(np.linspace(0,b-1,min(26,b),dtype=int))
        sub=[task(catalog[j][1][3:5])[1] for j in ix]
        y,h,r=contextual(sub,actor,True)
        dr=int(np.max(np.abs(y-ranks[ix])))
        dz=float(np.max(np.abs(h-features[ix])))
        print('rebatch',n,b,len(grouped),dr,round(dz,6),flush=True)
        check((r==route[ix]).all() and dr<=12 and np.isfinite(dz) and dz<=.35,'dispatch replay')
    start=0
    for key,rows in pending:
        end=start+len(rows)
        part=slice(start,end)
        buf=io.BytesIO()
        keys=np.asarray([row[0] for i,row in rows],dtype='S64')
        np.savez(buf,keys=keys,rank=ranks[part],z=features[part],
                 route=route[part],calls=np.array([calls[part].sum()],dtype='<i4'))
        yield key,rows,zlib.compress(buf.getvalue(),2)
        start=end
    check(start==b,'uncharged rows')


def run(a):
    freeze()
    t=cpu()
    index=routes(a.root/'outcomes/lessons83.sqlite')
    out,h=prepared(a.input,a.restrict)
    actor=network(a.root,a.cache)
    cfg=dict(source=code(),actor=actor.model.metadata,labels=h,restrict=a.restrict,
             block=8192,order='width then expert')
    print('schedule',sha(raw(cfg)),{k:len(v) for k,v in out.items()},cpu()-t,flush=True)
    db=initialize(a.output,cfg)
    stats=Counter()
    seen=set()
    def accept(k,rows,ck,body):
        z,r,route,calls=decode(body,ck,rows)
        seen.update(route.tolist())
        stats.update(cases=len(rows),forwards=calls,bytes=len(body))
    for n,group in sorted(out.items()):
        chunks=list(blocks({n:group}))
        for s in range(0,len(chunks),16):
            portion=chunks[s:s+16]
            present=db.execute('select count(*) from batches where i between ? and ?',
                               (portion[0][0],portion[-1][0])).fetchone()[0]
            check(present in (0,len(portion)),'partial transaction')
            if present:
                for k,rows in portion:
                    ck,body=db.execute('select digest,body from batches where i=?',(k,)).fetchone()
                    accept(k,rows,ck,body)
            else:
                with db:
                    for k,rows,body in packets(portion,index,actor,a.audit):
                        ck=sha(body)
                        accept(k,rows,ck,body)
                        db.execute('insert into batches values(?,?,?)',(k,ck,body))
            print(portion[-1][0],dict(stats),len(seen),round(cpu()-t,4),
                  resource.getrusage(0).ru_maxrss,flush=True)
    check(stats['cases']==sum(map(len,out.values())),'features missing')
    print('features',digest(db),dict(stats),len(seen),round(cpu()-t,4),resource.getrusage(0).ru_maxrss)
    db.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('input',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--audit',action='store_true')
    ap.add_argument('--cache',type=int,default=72)
    ap.add_argument('--restrict',type=int,default=0)
    run(ap.parse_args())
