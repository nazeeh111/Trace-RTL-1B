"""Checkpoint cost-aware supervision over the fixed live-state split."""
from dominance import (code as solver,synthesize,Counter,sha,check,Path,np,time,json)
from survival import stream as sources,code as source_code
from collections import defaultdict
import argparse
import sqlite3
import zlib
import hashlib
import resource


def code():
    return sha(Path(__file__).read_bytes()+(solver()+source_code()).encode())


def raw(v):return json.dumps(v,separators=(',',':'),sort_keys=True).encode()


def key(rows):
    return sha(repr(rows).encode())


def blocks(source,limit,size):
    # Group repetitions by exact position, not by arity, to preserve
    # prefixes when the underlying collection is extended.
    rows=[]
    for row in sources(source,limit):
        rows.append(row)
        if len(rows)==size:
            yield rows
            rows=[]
    if rows:yield rows


def evaluate(rows,cfg):
    stats=Counter()
    groups=defaultdict(list)
    targets=[]
    for i,(name,tag,seed,t,exact,p,d,r) in enumerate(rows):
        check(2<=len(p.inputs)<=8,'unsupported solver width')
        groups[len(p.inputs)].append((i,p,d,r))
        targets.append(None)
    for n,g in groups.items():
        ans,costs=synthesize([p for i,p,d,r in g],cfg['depth'],cfg['budget'],cfg['extra'])
        for (i,p,d,r),(ds,cs,db,cb,last,left,right,w),values in zip(g,ans,costs.tolist(),strict=True):
            stats.update(rows=1,expanded=values[0],compatible=values[1],supports=values[2],
                         programs=values[3],bounds=values[4],full=int(last==cfg['depth']))
            if ds<0:
                check(d>last,'lost incumbent')
                stats['noanswer']+=1
            else:
                check(0<ds<=d and cs>=cb and (db==ds or db>ds and cb<cs),'incorrect certificate')
                stats.update(short_cost=cs,area_cost=cb,shorter=int(ds<d),longer=int(db>ds),
                             solved=1,disjoint=int(not set(r).intersection(right)),
                             alternatives=len(right),shared=sum(int(bool(a%4)) for a in right),
                             both=sum(int(a%4==3) for a in right),
                             new=int(bool(set(right)-set(r))),certified=int(last==cfg['depth']))
                if db>ds and last==cfg['depth']:stats['certified_longer']+=1
            targets[i]=[ds,cs,db,cb,last,left,right,None if w is None else [w.gates,w.roots]]
    return targets,stats


def decode(cfg,row,src,start):
    i,count,tag,digest,blob,s,cpu,wall=row
    check(i==start and tag==src and sha(blob+bytes(s,'utf8'))==digest,'different source or rows')
    data=json.loads(zlib.decompress(blob))
    stats=json.loads(s)
    check(len(data)==count==stats['rows'] and cpu>=0 and wall>=0,'checkpoint')
    return data,stats


def stream(source,limit,file,mode):
    check(mode in ('witness','short','cost','complete'),'teacher')
    db=sqlite3.connect(f'file:{file}?mode=ro',uri=True)
    cfg=json.loads(db.execute('select config from meta').fetchone()[0])
    check(cfg['code']==code(),'label version')
    pos=0
    for rows in blocks(source,limit,cfg['batch']):
        saved=db.execute('select * from blocks where i=?',(pos,)).fetchone()
        check(saved,'missing label block')
        records,_=decode(cfg,saved,key(rows),pos)
        for row,current in zip(rows,records,strict=True):
            name,tag,seed,t,exact,p,d,r=row
            ds,cs,d_best,cb,last,left,right,w=current
            if ds>0 and mode!='witness' and (mode!='complete' or last==cfg['depth']):
                d,r=(ds,left) if mode=='short' else (d_best,right)
            yield name,tag,seed,t,exact,p,d,r
        pos+=len(rows)
    db.close()


def main(a):
    start=time.process_time()
    clock=time.monotonic()
    cfg=dict(code=code(),budget=a.budget,extra=a.extra,depth=a.depth,batch=a.batch,limit=a.limit)
    db=sqlite3.connect(a.out)
    db.executescript('''
       pragma journal_mode=WAL;
       create table if not exists meta(config text);
       create table if not exists blocks(i integer primary key,n integer,src text,digest text,
                              data blob,stats text,cpu real,wall real);
    ''')
    if not db.execute('select * from meta').fetchone():
        db.execute('insert into meta values(?)',(raw(cfg).decode(),))
        db.commit()
    check(json.loads(db.execute('select config from meta').fetchone()[0])==cfg,'changed configuration')
    check(1<=a.batch<=1024 and a.limit>0,'invalid sizes')
    total=Counter()
    pos=0
    sig=hashlib.sha256()
    cpu=wall=0.
    for k,rows in enumerate(blocks(a.source,a.limit,a.batch)):
        token=key(rows)
        entry=db.execute('select * from blocks where i=?',(pos,)).fetchone()
        if not entry:
            t=time.process_time();u=time.monotonic()
            values,stats=evaluate(rows,cfg)
            blob=zlib.compress(raw(values),3)
            charges=raw(dict(stats))
            entry=(pos,len(rows),token,sha(blob+charges),blob,charges.decode(),time.process_time()-t,time.monotonic()-u)
            db.execute('insert into blocks values(?,?,?,?,?,?,?,?)',entry)
            db.commit()
        data,stats=decode(cfg,entry,token,pos)
        sig.update((token+entry[3]).encode())
        total.update(stats)
        cpu+=entry[6];wall+=entry[7]
        pos+=len(rows)
        if k%4==0:print(pos,total['solved'],total['longer'],total['disjoint'],round(cpu,3),round(wall,3))
        if k+1==a.until:return
    check(pos==total['rows']==db.execute('select sum(n) from blocks').fetchone()[0],'coverage')
    report=dict(config=cfg,identity=sig.hexdigest(),counts=total,cpu=cpu,wall=wall,
               invocation=[time.process_time()-start,time.monotonic()-clock],
               peak_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0)
    a.out.with_suffix('.json').write_bytes(raw(report)+b'\n')
    print(json.dumps(report))
    db.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('source','out'):parser.add_argument(k,type=Path)
    for k,v in dict(depth=7,limit=11520,batch=256,budget=350000,extra=200000,until=0).items():
        parser.add_argument('--'+k,type=int,default=v)
    main(parser.parse_args())
