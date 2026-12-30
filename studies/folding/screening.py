"""Estimate the headroom of column-wise assignments on generated words."""
from affinity import (np,Puzzle,realize,raw,code,sha,read,restore,Counter,
                      json,check,solve,time,Path)
from fold import replay,summary,risk
import argparse,sqlite3,zlib,resource


def probe(t):
    candidates={}
    visited={}
    arms=('identity','mirror','rotate','reweight')
    baseline=realize(t)[1]
    for k in range(t.selectors):
        for method in arms:
            step=solve(t,k,0,method)
            tag=raw(step)
            if tag not in visited:
                _,result=realize(t,[step])
                visited[tag]=result
            else:result=visited[tag]
            candidates.setdefault(method,[]).append(result)
    return dict(original=baseline,arms=candidates,count=len(visited))


def test(a):
    sample=read(a.data)['parts'][a.part][:a.limit]
    db=sqlite3.connect(a.out)
    db.executescript('pragma journal_mode=WAL;create table if not exists probe(key text primary key,tag text,cpu real,dt real,data blob);')
    stamp=sha(raw([code(),sha(Path(__file__).read_bytes())]))
    by_name={}
    counts=Counter()
    groups={}
    for i,row in enumerate(sample):
        key=row['hash']
        q=db.execute('select tag,cpu,dt,data from probe where key=?',(key,)).fetchone()
        if not q:
            t=restore(row)
            start=time.process_time()
            w=time.monotonic()
            data=zlib.compress(raw(probe(t)))
            q=(stamp,time.process_time()-start,time.monotonic()-w,data)
            with db:db.execute('insert into probe values(?,?,?,?,?)',(key,*q))
        tag,cpu,dt,raw_result=q
        check(stamp==tag,'different protocol')
        result=json.loads(zlib.decompress(raw_result))
        counts.update(cpu=cpu,wall=dt,states=1,programs=result['count'])
        best={k:min(v['price'] for v in values) for k,values in result['arms'].items()}
        best['axial']=result['original']['price']
        base=min(best['identity'],best['axial'])
        best['oracle']=min(best.values())
        best['simple']=min(best['identity'],best['mirror'],best['rotate'])
        for k,score in best.items():
            by_name.setdefault(k,Counter()).update(cheaper=score<base,larger=score>base,total=score,
                                                     delta=max(0,base-score),gain=max(0,base-score)/max(base,1))
        g=groups.setdefault(row['family'],Counter())
        g.update(count=1,base=base,gain=base-best['oracle'],wins=best['oracle']<base,
                 lift=int(best['reweight']<min(base,best['simple'])))
        if i<5 or i%25==24:print(i,row['family'],best,round(counts['cpu'],2),flush=True)
    print('groups',{k:dict(x) for k,x in groups.items()})
    for k,v in by_name.items():print(k,dict(v))
    print('total',dict(counts),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for f in ('data','out'):p.add_argument(f,type=Path)
    p.add_argument('--limit',type=int,default=140)
    p.add_argument('--part',choices=['train','selection'],default='train')
    test(p.parse_args())
