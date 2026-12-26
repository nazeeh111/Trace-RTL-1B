"""Generate resumable shortest-program targets from lifetime queries.

Use the original reservoir order and split, before perturbing or replaying
a single gate. Censored searches have no targets. Their incomplete
horizon is retained for measuring solver coverage.
"""
from lifetime import solve,actions,check,sha,code as engine
from corpus import identity,read
from specification import Solution
from switch_data import batches
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import resource
import sqlite3
import time
import zlib


def code():
    return sha(Path(__file__).read_bytes()+engine().encode())


def label(rows,limit,cap):
    groups=defaultdict(list)
    stats=Counter()
    records={}
    for tag,seed,kind,body in rows:
        p,a=read(body)
        check(tag==identity(p) and kind not in ('mix','blend'),'task')
        groups[len(p.inputs)].append((tag,p,a))
    for n,examples in sorted(groups.items()):
        d,xors,cells,w,spent,last=solve([q[1] for q in examples],limit,cap)
        for name,count in zip(('queries','compatible','deletions','supports','terminals','priced'),
                              spent.sum(0).tolist(),strict=True):
            stats[name]+=count
        for (tag,p,a),dist,u,c,ans,cut in zip(examples,d.tolist(),xors,cells,w,last.tolist(),strict=True):
            stats['tasks']+=1
            stats['coupled']+=int(not p.cartesian())
            stats['width%d'%n]+=1
            row=[tag,dist]
            if dist==-3:
                check(len(a.gates)>=cut>0,'wrong cutoff')
                stats['cut%d'%cut]+=1
                row.append(cut)
            elif dist==-1:
                check(len(a.gates)>limit,'missed witness')
                stats['longer']+=1
            else:
                check(len(a.gates)>=dist,'longer than witness')
                stats['depth%d'%dist]+=1
                stats['solved']+=1
                stats['solved_coupled']+=int(not p.cartesian())
                stats['shorter']+=int(len(a.gates)>dist)
                stats['saved_gates']+=len(a.gates)-dist
                stats['witness_gates']+=len(a.gates)
                if dist>0:
                    stats['cell_units']+=int(c.min())
                    best=c==c.min()
                    xor=u==u.min()
                    front=np.array([q in a.gates for q in actions(n)])
                    check(front.any(),'no input instruction')
                    stats['excluded']+=int(not (front&(c<255)).any())
                    stats['changed']+=int(not (front&best).any())
                    stats['changed_xor']+=int(not np.array_equal(xor,best))
                    stats['disjoint_xor']+=int(not (xor&best).any())
                    stats['unique']+=int(best.sum()==1)
                row.extend((u.tobytes().hex(),c.tobytes().hex(),ans.gates,ans.roots))
            records[tag]=row
    return zlib.compress(json.dumps([records[t] for t,*_ in rows],separators=(',',':')).encode(),4),stats


def unpack(buf,rows):
    for record,(tag,seed,kind,body) in zip(json.loads(zlib.decompress(buf)),rows,strict=True):
        key,d,*rest=record
        p,a=read(body)
        check(tag==key==identity(p) and d in (-3,-1,*range(8)),'row')
        if d>=0:
            xor,c,gates,roots=rest
            y,z=[np.frombuffer(bytes.fromhex(v),dtype=np.uint8) for v in (xor,c)]
            n=len(p.inputs)
            check(len(y)==len(z)==n*(n-1)*5//2 and len(gates)==d and (z.min()<255)==(d>0)
                  and np.array_equal(y==255,z==255),'targets')
            b=Solution(tuple(map(tuple,gates)),tuple(roots)).verify(p)
            if d:check(z[list(actions(n)).index(b.gates[0])]==z.min(),'expensive witness')
            yield tag,p,a,d,y,z,b
        else:
            check((d==-3 and len(rest)==1 and 1<=rest[0]<=7) or (d==-1 and not rest),'spurious labels')
            yield tag,p,a,d,None,None,None


def stream(path,source,fold):
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        rev,cfg=db.execute('select code,cfg from meta').fetchone()
        check(rev==code() and fold in ('dev','fit'),'label revision')
        config=json.loads(cfg)
        tasks=list(batches(source,config['stop'],fold,config[fold]))
        m=hashlib.sha256()
        i=0
        for lo,h,k,buf in db.execute('select i,src,hash,buf from chunks where fold=? order by i',(fold,)):
            rows=tasks[i:i+config['batch']]
            check(lo==i and sha(buf)==k and sha(repr(rows).encode())==h,'chunk integrity')
            m.update((h+k).encode())
            yield from unpack(buf,rows)
            i+=len(rows)
        stamp=db.execute('select tag,count from splits where fold=?',(fold,)).fetchone()
        check(i==len(tasks) and stamp==(m.hexdigest(),i),'incomplete fold')


def main(a):
    check(a.stop>0 and a.fit>=0 and a.dev>=0 and 1<=a.batch<=1024,'flags')
    db=sqlite3.connect(a.out)
    db.executescript('''
        create table if not exists meta(code text,cfg text);
        create table if not exists chunks(fold text,i int,src text,hash text,buf blob,
                          stats text,cpu real,wall real,primary key(fold,i));
        create table if not exists splits(fold text primary key,tag text,count int,stats text);
    ''')
    config=json.dumps({k:getattr(a,k) for k in ('stop','batch','fit','dev','limit','cap')},sort_keys=True)
    if not db.execute('select * from meta').fetchall():
        with db:db.execute('insert into meta values(?,?)',(code(),config))
    check(db.execute('select * from meta').fetchall()==[(code(),config)],'configuration changed')
    done=0
    seen=set()
    group={}
    for fold in ('dev','fit'):
        tasks=list(batches(a.source,a.stop,fold,getattr(a,fold)))
        check(bool(tasks),'empty fold')
        summary=Counter()
        m=hashlib.sha256()
        for lo in range(0,len(tasks),a.batch):
            rows=tasks[lo:lo+a.batch]
            for tag,seed,kind,body in rows:
                check(group.setdefault(seed,fold)==fold and tag not in seen,'data overlap')
                seen.add(tag)
            h=sha(repr(rows).encode())
            record=db.execute('select src,hash,buf,stats from chunks where fold=? and i=?',(fold,lo)).fetchone()
            if record:
                src,k,buf,raw=record
                check(src==h and sha(buf)==k,'bad checkpoint')
                stats=json.loads(raw)
            else:
                if a.until and done>=a.until:return
                cpu=time.process_time()
                wall=time.monotonic()
                buf,stats=label(rows,a.limit,a.cap)
                check(len(list(unpack(buf,rows)))==len(rows),'count')
                k=sha(buf)
                cpu=time.process_time()-cpu
                wall=time.monotonic()-wall
                with db:db.execute('insert into chunks values(?,?,?,?,?,?,?,?)',
                    (fold,lo,h,k,buf,json.dumps(stats,sort_keys=True),cpu,wall))
                if done%8==0:print(fold,lo,stats['solved'],stats['depth5']+stats['depth6']+stats['depth7'],stats['shorter'],
                                    round(cpu,3),round(wall,3),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                done+=1
            summary.update(stats)
            m.update((h+k).encode())
        stamp=(fold,m.hexdigest(),len(tasks),json.dumps(summary,sort_keys=True))
        with db:db.execute('insert or ignore into splits values(?,?,?,?)',stamp)
        check(db.execute('select * from splits where fold=?',(fold,)).fetchone()==stamp,'fold mismatch')
        cpu,wall=db.execute('select sum(cpu),sum(wall) from chunks where fold=?',(fold,)).fetchone()
        print(fold,m.hexdigest(),dict(summary),round(cpu,3),round(wall,3))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('source','out'):parser.add_argument(field,type=Path)
    for k,v in dict(batch=192,limit=7,cap=3000000,fit=0,dev=3072,stop=1190,until=0).items():parser.add_argument('--'+k,type=int,default=v)
    main(parser.parse_args())
