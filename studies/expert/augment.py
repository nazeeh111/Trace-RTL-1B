"""An independent pass over trajectories, paired by hashes at read time.

Run alongside curriculum.py. The fast one-step terminal test must exclude
exactly the states that the deeper oracle calls zero- or one-gate solutions.
The model sees no teacher data as inputs. Verify the re-encoded action
features, the route, the action count and the trajectory position.
"""
from curriculum import (FORGE,HERE,INDEX,STRIPE,check,sha,code as target_code,
                        file_sha,read,weights,visit_version,batches,projects,
                        branch,Tree,moments,PURE,Empty,key,stream as targets,fixed)
from fibers import version,direct,WIDTH
from prior import encode
from search import terminal
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
import argparse
import sqlite3
import json
import time
import resource
import hashlib
import struct
import zlib
import shutil


def code():
    return sha(Path(__file__).read_bytes()+version().encode()+target_code().encode())


def token(x,n,r,src,t):
    return hashlib.blake2b(struct.pack('<BHBB',n,r,src,t)+x.tobytes(),digest_size=16).digest()


def process(records,tree,seen):
    data=defaultdict(list)
    hashes=[]
    for row in records:
        x,p=row[:2]
        if len(x)>12 or p.mask.bit_length()>256:continue
        digest=bytes.fromhex(key(x,p))
        if digest in seen:continue
        seen.add(digest)
        hashes.append(digest)
        data[len(x)].append(row)
    parts=defaultdict(bytearray)
    counts=Counter()
    for n,group in sorted(data.items()):
        for i in range(0,len(group),64):
            batch=group[i:i+64]
            sol=terminal([row[:2] for row in batch])
            rows=[b for b,s in zip(batch,sol,strict=True) if s[2]<-1]
            if not rows:continue
            calls=[row[:2] for row in rows]
            x=encode(calls,Empty()).astype(np.float16)
            route=tree(moments(torch.from_numpy(x)))
            x=np.ascontiguousarray(x[:,:,PURE])
            f=direct(calls)
            raw=f.view(np.uint8).reshape(len(f),-1,2).transpose(0,2,1).copy()
            for idx,(signals,p,z,src,t,old) in enumerate(rows):
                r=int(route[idx])
                buf=parts[r//STRIPE]
                buf+=token(x[idx],n,r,src,t)
                buf+=raw[idx].tobytes()
                counts['states']+=1
                counts['actions']+=len(f[idx])
                counts['size%d'%n]+=1
                counts['joint_rescue']+=int((f[idx,:,1:3]>0).any())
                counts['joint_discriminates']+=int(np.ptp(f[idx,:,:8],axis=0).max()>0)
    return b''.join(hashes),counts,[(a,zlib.compress(b,2)) for a,b in sorted(parts.items())]


def paired(db,aux,fold,stripe,*,limit=0):
    from curriculum import decode
    query='select source,i,digest,buf from blocks where fold=? and stripe=? order by source,i'
    one=db.execute(query,(fold,stripe))
    two=aux.execute(query,(fold,stripe))
    import itertools
    for a,b in itertools.zip_longest(one,two):
        if limit and any(r is not None and (r[0] or r[1]>=limit) for r in (a,b)):
            if not all(r is None or r[0] or r[1]>=limit for r in (a,b)):raise ValueError('truncated stripe')
            break
        check(a is not None and b is not None and a[:2]==b[:2],'source mismatch')
        check(sha(a[3])==a[2] and sha(b[3])==b[2],'paired data corruption')
        block=memoryview(zlib.decompress(b[3]))
        pos=0
        for row in decode(a[3]):
            r,n,x,y,c,src,d,t=row
            check(r//STRIPE==stripe and block[pos:pos+16]==token(x,n,r,src,t),'trajectory mismatch')
            pos+=16
            size=len(y)*WIDTH
            f=np.frombuffer(block,np.uint8,2*size,pos).reshape(2,size).T.copy().view(np.float16)
            pos+=2*size
            yield (*row,f.reshape(len(y),WIDTH))
        check(pos==len(block),'unpaired record')


def require(db,aux,limit=0):
    stamps=[]
    for base,expected in [(db,target_code()),(aux,code())]:
        row,text=base.execute('select * from settings').fetchone()
        check(row==expected,'augment code')
        stamps.append(text)
    check(stamps[0]==stamps[1],'augment configuration')
    cfg=json.loads(stamps[0])
    if limit:check(limit%cfg['batch']==0 or limit==cfg['fit'],'partial batch')
    summary={}
    for fold in ('dev','fit'):
        query='select source,i,src,checkseen,stats from jobs where fold=? order by source,i'
        def pull(d):
            return [(origin,i,tag,h,json.loads(stats)['states']) for origin,i,tag,h,stats in d.execute(query,(fold,))
                    if fold=='dev' or not limit or origin==0 and i<limit]
        jobs=pull(db)
        check(jobs and jobs==pull(aux),'independent job mismatch')
        if limit and fold=='fit':
            check([r[1] for r in jobs]==list(range(0,limit,cfg['batch'])),'missing fit pass')
        else:
            for base in (db,aux):
                val=base.execute('select summary from splits where fold=?',(fold,)).fetchone()
                check(val and sum(r[-1] for r in jobs)==json.loads(val[0])['states'],'incomplete split')
        summary[fold]={'digest':sha(repr(jobs).encode()),'states':sum(r[-1] for r in jobs)}
    return cfg,summary


def run(a):
    torch.set_num_threads(1)
    check(shutil.disk_usage(a.out.parent).free>=2*1024**3,'scratch')
    meta,tensors=weights(a.index)
    n=meta['parameters']['experts']
    tree=Tree(tensors['routing'],n)
    db=sqlite3.connect(a.out)
    visits=sqlite3.connect(f'file:{a.visits}?mode=ro',uri=True)
    visit_code,conf=visits.execute('select * from settings').fetchone()
    check(visit_code==visit_version() and json.loads(conf)['stop']==a.stop,'visits')
    db.executescript('''
        create table if not exists settings(code text,conf text);
        create table if not exists jobs(fold text,source int,i int,src text,seen blob,checkseen text,
          stats text,cpu real,wall real,primary key(fold,source,i));
        create table if not exists blocks(fold text,source int,i int,stripe int,digest text,buf blob,
          primary key(fold,stripe,source,i));
        create table if not exists splits(fold text primary key,digest text,summary text);
    ''')
    config=dict(stop=a.stop,batch=a.batch,fit=a.fit,dev=a.dev,index=file_sha(a.index),experts=n,trace=json.loads(conf))
    fixed(db,'settings',(code(),json.dumps(config,sort_keys=True)))
    seen=set()
    tags=set()
    parents={}
    new=0
    for fold in ('dev','fit'):
        tasks=list(batches(a.source,a.stop,fold,getattr(a,fold)))
        check(tasks and len(tasks)==(getattr(a,fold) or len(tasks)),'missing tasks')
        for tag,seed,kind,body in tasks:
            check(tag not in tags and parents.setdefault(seed,fold)==fold and kind not in ('mix','blend'),'overlap')
            tags.add(tag)
        def sources():
            for i in range(0,len(tasks),a.batch):
                rows=tasks[i:i+a.batch]
                yield 0,i,sha(repr(rows).encode()),projects(rows)
            info=config['trace']
            query='select lo,src,tag,data from visits where fold=? order by lo'
            for i,src,h,b in visits.execute(query,(fold,)):
                rows=tasks[i:min(i+info['batch'],info[fold])]
                if len(rows)<min(info['batch'],info[fold]-i):break
                check(src==sha(repr(rows).encode()) and sha(b)==h,'trace rows')
                yield 1,i,h,branch(b,{t:(s,k) for t,s,k,_ in rows})
        total=Counter()
        manifest=hashlib.sha256()
        for source,i,src,records in sources():
            params=fold,source,i
            manifest.update(src.encode())
            old=db.execute('select src,seen,checkseen,stats from jobs where fold=? and source=? and i=?',params).fetchone()
            if old:
                origin,packed,fingerprint,stats=old
                check(origin==src and sha(packed)==fingerprint and len(packed)%32==0,'cached data')
                before=len(seen)
                seen.update(packed[j:j+32] for j in range(0,len(packed),32))
                check(len(seen)-before==len(packed)//32,'duplicate examples')
                counts=json.loads(stats)
            else:
                if a.until and new>=a.until:return
                start=time.process_time();w=time.monotonic()
                packed,counts,parts=process(records,tree,seen)
                with db:
                    for stripe,block in parts:
                        db.execute('insert into blocks values(?,?,?,?,?,?)',(*params,stripe,sha(block),block))
                    cpu=time.process_time()-start
                    wall=time.monotonic()-w
                    db.execute('insert into jobs values(?,?,?,?,?,?,?,?,?)',(*params,src,packed,
                        sha(packed),json.dumps(counts,sort_keys=True),cpu,wall))
                if new%6==0:print(fold,source,i,counts['states'],counts['joint_discriminates'],
                          round(cpu,2),round(wall,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                new+=1
            total.update(counts)
            token=db.execute('select stripe,digest from blocks where fold=? and source=? and i=? order by stripe',params)
            manifest.update(repr(token.fetchall()).encode())
        stamp=(fold,manifest.hexdigest(),json.dumps(total,sort_keys=True))
        with db:
            db.execute('insert or ignore into splits values(?,?,?)',stamp)
            check(db.execute('select * from splits where fold=?',(fold,)).fetchone()==stamp,'split mismatch')
        cpu,wall=db.execute('select sum(cpu),sum(wall) from jobs where fold=?',(fold,)).fetchone()
        print(fold,stamp[1],stamp[2],round(cpu,3),round(wall,3))
    if a.verify:
        original=sqlite3.connect(f'file:{a.verify}?mode=ro',uri=True)
        cfg,manifest=require(original,db)
        for fold in ('dev','fit'):
            observed=sum(1 for stripe in range((n+STRIPE-1)//STRIPE) for row in paired(original,db,fold,stripe))
            check(observed==manifest[fold]['states'],'record count')
            print('verified',fold,observed)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ['source','visits','out']:p.add_argument(field,type=Path)
    p.add_argument('--index',type=Path,default=INDEX)
    p.add_argument('--verify',type=Path)
    for field,v in dict(fit=0,dev=3072,stop=1190,batch=192,until=0).items():
        p.add_argument('--'+field,type=int,default=v)
    run(p.parse_args())
