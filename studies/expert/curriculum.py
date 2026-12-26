"""Cache all frontiers of witness programs, plus states during compact search.

Each batch is transactionally checkpointed. No held-out test family enters
this database. The development split has priority during deduplication.
Off-policy misses are right-censored by a finite horizon.
"""
from cell_labels import FORGE,HERE,price,check,version,sha,step
from specification import close
from corpus import read,identity
from bank import fold_batch
from operand import PURE,Empty
from switch_router import Tree,moments,version as router_version
from switch_data import batches
from package import read as weights,sha as file_sha
from prior import address
from visit import key,unpack,version as visit_version
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import resource
import shutil
import sqlite3
import struct
import time
import zlib

INDEX=FORGE/'weights/switch-1b.safetensors'
STRIPE=32
WITNESS=1
SHORTEST=2
XOR=4
CELLS=8


def code():
    return sha(Path(__file__).read_bytes()+version().encode()+router_version().encode()+visit_version().encode())


def walk(p,answer):
    """Canonical and retained-divisor trajectories share the same witness."""
    live=p.inputs
    use=tuple(range(len(live)))
    mask=p.mask
    for t,(i,j,k) in enumerate(answer.gates[:-1]):
        full=tuple(range(len(live)))
        for source,ix in enumerate((use,full)):
            if source and (use==full or len(full)>12):continue
            x=tuple(live[v] for v in ix)
            if len(x)<2 or close(x,p) is not None:continue
            index={u:a for a,u in enumerate(ix)}
            # Multiple legal instruction orderings provide a set-valued label.
            z=tuple((index[a]*len(x)+index[b])*5+op for a,b,op in answer.gates[t:]
                    if a in index and b in index)
            check(bool(z),'empty frontier')
            yield x,p,z,source,t,None
        live=live+(step(i,j,k,live,mask),)
        needed={u>>1 for u in answer.roots if u>=0}
        for a,b,_ in answer.gates[t+1:]:needed.update((a,b))
        use=tuple(s for s in range(len(live)) if s in needed)


def projects(rows):
    for tag,_,_,body in rows:
        p,a=read(body)
        check(identity(p)==tag,'example identity')
        yield from walk(p,a)


def branch(buf,roots):
    for tag,seed,kind,p,d,h,raw,root in unpack(buf):
        check(roots.get(tag)==(seed,kind),'trace split')
        check((d==-1 or 2<=d<=h) and h==(3 if len(p.inputs)<=6 else 2),'trace bounds')
        if not root:yield p.inputs,p,(),2,255,(d,raw)


def oracle(rows):
    return price([(v,p) for v,p,*_ in rows],3 if len(rows[0][0])<=6 else 2)


def assign(rows,k,tree,stats,streams,job):
    n=len(rows[0][0])
    dummy=(int(address(n)[0]),)
    batch=[(x,p,z or dummy) for x,p,z,*_ in rows]
    x,y=fold_batch(batch,Empty())
    route=tree(moments(torch.from_numpy(x)))
    x=np.ascontiguousarray(x[:,:,PURE])
    # Byte-major feature storage reduces repeated half precision exponents.
    features=x.view(np.uint8).reshape(len(x),-1,2).transpose(0,2,1).copy()
    mode=np.array([r[3] for r in rows])
    y[mode==2]=0
    dist,xors,cells=job.result()
    for i,(_,_,_,src,t,old) in enumerate(rows):
        d=int(dist[i])
        if old is not None:check((d,xors[i].tobytes())==old,'off-policy oracle disagreement')
        if d in (0,1):
            stats['terminal']+=1
            continue
        check(d in (-1,2,3),'invalid horizon')
        stats['source%d'%src]+=1
        if d>=2:
            feasible=xors[i]!=255
            best_xor=xors[i]==xors[i].min()
            cheap=cells[i]==cells[i].min()
            check(feasible.any() and (cheap<=feasible).all(),'infeasible target')
            if src!=2:
                target=y[i].astype(bool)
                stats['witness_exact']+=1
                stats['excluded_witness']+=int(not (target&feasible).any())
                stats['disjoint_witness']+=int(not (target&cheap).any())
                stats['changed_witness']+=int(not np.array_equal(target,cheap))
            y[i]|=SHORTEST*feasible.astype(np.uint8)|XOR*best_xor.astype(np.uint8)|CELLS*cheap.astype(np.uint8)
            stats['depth%d'%d]+=1
            stats['unique_price']+=int(cheap.sum()==1)
            stats['changed_xor']+=int(not np.array_equal(cheap,best_xor))
            stats['changed_feasible']+=int(not np.array_equal(cheap,feasible))
            stats['disjoint_xor']+=int(not (cheap&best_xor).any())
        else:stats['censored']+=1
        stats.update(states=1,literals=2*n,actions=y.shape[1])
        r=int(route[i])
        check(0<=r<k,'bad leaf')
        s=streams[r//STRIPE]
        s+=struct.pack('<HBBbB',r,n,src,d,t)
        s+=features[i].tobytes()+y[i].tobytes()+cells[i].tobytes()


def build(rows,k,tree,seen,pool):
    groups=defaultdict(list)
    streams=defaultdict(bytearray)
    keys=[]
    stats=Counter()
    for row in rows:
        x,p=row[:2]
        if len(x)>12 or p.mask.bit_length()>256:
            stats['large']+=1
            continue
        tag=bytes.fromhex(key(x,p))
        if tag in seen:
            stats['duplicate']+=1
            continue
        seen.add(tag)
        keys.append(tag)
        groups[len(x)].append(row)
    # Launch expensive exact labels first and gather in deterministic order.
    slices=[g[i:i+64] for n,g in sorted(groups.items()) for i in range(0,len(g),64)]
    futures={id(batch):pool.submit(oracle,batch) for batch in sorted(slices,
             key=lambda b:-(len(b[0][0])==6)*100-len(b[0][0]))}
    for batch in slices:
        assign(batch,k,tree,stats,streams,futures[id(batch)])
    return stats,b''.join(keys),[(a,zlib.compress(buf,2)) for a,buf in sorted(streams.items())]


def decode(buf):
    block=memoryview(zlib.decompress(buf))
    i=0
    while i<len(block):
        r,n,src,d,t=struct.unpack_from('<HBBbB',block,i)
        i+=6
        count=n*(n-1)*5//2
        size=count*len(PURE)
        a=np.frombuffer(block,np.uint8,size*2,i).reshape(2,size).T.copy().view(np.float16)
        i+=2*size
        y,cost=np.frombuffer(block,np.uint8,2*count,i).reshape(2,count)
        i+=2*count
        yield r,n,a.reshape(count,len(PURE)),y,cost,src,d,t
    check(i==len(block),'partial block')


def stream(db,fold,stripe):
    query='select digest,buf from blocks where fold=? and stripe=? order by source,i'
    for token,buf in db.execute(query,(fold,stripe)):
        check(sha(buf)==token,'corrupt block')
        yield from decode(buf)


def fixed(db,sql,values):
    old=db.execute('select * from '+sql).fetchall()
    if not old:
        with db:db.execute('insert into '+sql+' values('+','.join('?' for _ in values)+')',values)
    else:check(old==[values],sql+' version')


def run(a):
    torch.set_num_threads(1)
    check(shutil.disk_usage(a.out.parent).free>4*1024**3,'scratch space')
    meta,tensors=weights(a.index)
    k=meta['parameters']['experts']
    tree=Tree(tensors['routing'],k)
    db=sqlite3.connect(a.out)
    visits=sqlite3.connect(f'file:{a.visits}?mode=ro',uri=True)
    visit_code,conf=visits.execute('select * from settings').fetchone()
    check(visit_code==visit_version() and json.loads(conf)['stop']==a.stop,'visit configuration')
    db.executescript('''
        create table if not exists settings(code text,conf text);
        create table if not exists jobs(fold text,source int,i int,src text,seen blob,checkseen text,
          stats text,cpu real,wall real,primary key(fold,source,i));
        create table if not exists blocks(fold text,source int,i int,stripe int,digest text,buf blob,
          primary key(fold,stripe,source,i));
        create table if not exists splits(fold text primary key,digest text,summary text);
        ''')
    config=dict(stop=a.stop,batch=a.batch,fit=a.fit,dev=a.dev,index=file_sha(a.index),
                experts=k,trace=json.loads(conf))
    fixed(db,'settings',(code(),json.dumps(config,sort_keys=True)))
    pool=ThreadPoolExecutor(max_workers=a.threads)
    seen=set()
    parents={}
    roots={}
    new=0
    for fold in ('dev','fit'):
        tasks=list(batches(a.source,a.stop,fold,getattr(a,fold)))
        check(tasks and len(tasks)==(getattr(a,fold) or len(tasks)),'incomplete data')
        for tag,seed,kind,body in tasks:
            check(tag not in roots and parents.setdefault(seed,fold)==fold and
                  kind not in ('mix','blend'),'training overlap')
            roots[tag]=(seed,kind)
        manifest=hashlib.sha256()
        total=Counter(tasks=len(tasks),parents=len({t[1] for t in tasks}))
        def sources():
            for i in range(0,len(tasks),a.batch):
                rows=tasks[i:i+a.batch]
                yield 0,i,sha(repr(rows).encode()),projects(rows)
            vsize=config['trace'][fold]
            step_size=config['trace']['batch']
            end=min(vsize,len(tasks))
            for i in range(0,end,step_size):
                rows=tasks[i:min(i+step_size,vsize)]
                if len(rows)!=min(step_size,vsize-i):break
                src,h,b=visits.execute('select src,tag,data from visits where fold=? and lo=?',(fold,i)).fetchone()
                check(src==sha(repr(rows).encode()) and sha(b)==h,'trace records')
                yield 1,i,h,branch(b,{t:(s,c) for t,s,c,_ in rows})
        for origin,i,inputhash,rows in sources():
            params=(fold,origin,i)
            manifest.update(inputhash.encode())
            old=db.execute('select src,seen,checkseen,stats from jobs where fold=? and source=? and i=?',params).fetchone()
            if old:
                inp,packed,fingerprint,counts=old
                check(inp==inputhash and fingerprint==sha(packed) and len(packed)%32==0,'changed chunk')
                for j in range(0,len(packed),32):
                    tag=packed[j:j+32]
                    check(tag not in seen,'cached overlap')
                    seen.add(tag)
                stats=json.loads(counts)
            else:
                if a.until and new>=a.until:return
                t=time.process_time()
                w=time.monotonic()
                stats,packed,parts=build(rows,k,tree,seen,pool)
                with db:
                    for stripe,part in parts:
                        db.execute('insert into blocks values(?,?,?,?,?,?)',(*params,stripe,sha(part),part))
                    cpu=time.process_time()-t
                    wall=time.monotonic()-w
                    db.execute('insert into jobs values(?,?,?,?,?,?,?,?,?)',(*params,inputhash,packed,
                        sha(packed),json.dumps(stats,sort_keys=True),cpu,wall))
                if new%6==0:print(fold,origin,i,stats['states'],stats['depth2'],stats['depth3'],
                        round(cpu,2),round(wall,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                new+=1
            total.update(stats)
            token=db.execute('select stripe,digest from blocks where fold=? and source=? and i=? order by stripe',params)
            manifest.update(repr(token.fetchall()).encode())
        stamp=(fold,manifest.hexdigest(),json.dumps(total,sort_keys=True))
        with db:
            db.execute('insert or ignore into splits values(?,?,?)',stamp)
            check(db.execute('select * from splits where fold=?',(fold,)).fetchone()==stamp,'split mismatch')
        cpu,wall=db.execute('select sum(cpu),sum(wall) from jobs where fold=?',(fold,)).fetchone()
        print(fold,stamp[1],stamp[2],round(cpu,3),round(wall,3))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ['source','visits','out']:p.add_argument(field,type=Path)
    p.add_argument('--index',type=Path,default=INDEX)
    for field,v in dict(fit=0,dev=3072,stop=1190,batch=192,threads=3,until=0).items():
        p.add_argument('--'+field,type=int,default=v)
    run(p.parse_args())

