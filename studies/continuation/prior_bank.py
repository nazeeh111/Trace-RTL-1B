"""Freeze multiple gate priors on the deduplicated training frontiers.

No program from the development or independent partitions enters this bank.
The calibration subset holds out parents from the decoder fit. The frozen
sparse prior may have seen them, so it is not an independent evaluation.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'expert'))
import fast_policy as runtime
from fast_policy import torch,np,C,sha,check,Counter
from cost_frontier import stream,code as labels
from policybeam import load,file_sha
from cached_switch import moments
from collections import defaultdict
import resource
import sqlite3
import zlib
import argparse
import json
import time
import hashlib


def code():
    return sha(Path(__file__).read_bytes()+(labels()+runtime.code()).encode())


def encode(x):
    return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def population(train,oracle,limit):
    groups=defaultdict(list)
    parents=[set(),set()]
    seen=set()
    digest=hashlib.sha256()
    for row in stream(train,limit,oracle,'cost'):
        key,tag,seed,t,exact,q,d,y=row
        check(key not in seen and y and 2<=len(q.inputs)<=8,'population')
        seen.add(key)
        split=int(int(sha(('outer-partition-'+str(seed)).encode())[:8],16)%10==3)
        parents[split].add(seed)
        digest.update(repr((row,split)).encode())
        groups[len(q.inputs)].append((q,split,d,y,key,tag,seed,t))
    check(not parents[0].intersection(parents[1]) and seen,'crossing parents')
    return groups,dict(n=len(seen),parents=list(map(len,parents)),digest=digest.hexdigest())


def batches(groups,block):
    for n,rows in sorted(groups.items()):
        for i in range(0,len(rows),block):yield n,i,rows[i:i+block]


def unpack(data,checksum,b,n):
    check(sha(data)==checksum,'damaged batch')
    raw=zlib.decompress(data)
    v=np.frombuffer(raw,'<f4').reshape(b,5*n*(n-1)//2,8)
    check(np.isfinite(v).all(),'invalid scores')
    return v


def reader(bank,groups,meta):
    db=sqlite3.connect('file:'+str(bank.resolve())+'?mode=ro',uri=True)
    cfg=json.loads(db.execute('select spec from config').fetchone()[0])
    check(cfg['source']==meta and cfg['code']==code(),'bank population')
    count=0
    for n,i,rows in batches(groups,cfg['batch']):
        data,checksum=db.execute('select data,digest from observations where width=? and pos=?',(n,i)).fetchone()
        yield n,i,rows,unpack(data,checksum,len(rows),n),checksum
        count+=len(rows)
    check(count==meta['n'],'truncated bank')
    db.close()


@torch.inference_mode()
def predict(model,compact,rows,n):
    batch=[(q.inputs,q) for q,*_ in rows]
    z,k,legal=compact.score(batch)
    x=C.observe(batch)
    flat=model.offline(x,n).log_softmax(1)
    full=model.logits(x,n).log_softmax(1)
    model.mode='shuffle'
    try:permuted=model.logits(x,n).log_softmax(1)
    finally:model.mode=''
    vals=np.stack([z,flat.numpy(),full.numpy(),permuted.numpy()],axis=2)
    data=np.concatenate([vals,k],axis=2).astype('<f4')
    check(np.isfinite(data).all() and all(legal[b].reshape(-1)[r[3]].all()
           for b,r in enumerate(rows)),'prior or target')
    return data


def main(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cpu=time.process_time()
    wall=time.monotonic()
    check(1<=a.batch<=512,'batch')
    groups,source=population(a.data,a.oracle,a.limit)
    print('states',source,{n:len(r) for n,r in groups.items()},flush=True)
    net,base=runtime.build('conditional@'+str(a.base)+'@'+str(a.index))
    joint,meta=load('joint',a.joint)
    cfg=encode(dict(source=source,base=base,compact=meta,batch=a.batch,code=code()))
    db=sqlite3.connect(a.out)
    db.executescript('''
    pragma journal_mode=WAL;
    create table if not exists config(spec blob);
    create table if not exists observations(width int,pos int,data blob,digest text,
                                    cpu real,wall real,primary key(width,pos));
    ''')
    row=db.execute('select spec from config').fetchone()
    if not row:
        db.execute('insert into config values (?)',(cfg,))
        db.commit()
    else:check(row[0]==cfg,'identity')
    digest=hashlib.sha256(cfg)
    seen=0
    for ix,(n,i,rows) in enumerate(batches(groups,a.batch)):
        saved=db.execute('select data,digest from observations where width=? and pos=?',(n,i)).fetchone()
        if saved is None:
            tick=time.process_time()
            clock=time.monotonic()
            val=predict(net.model,joint,rows,n)
            data=zlib.compress(val.tobytes(),2)
            checksum=sha(data)
            db.execute('insert into observations values(?,?,?,?,?,?)',
                       (n,i,data,checksum,time.process_time()-tick,time.monotonic()-clock))
            db.commit()
        else:data,checksum=saved
        unpack(data,checksum,len(rows),n)
        digest.update(checksum.encode())
        seen+=len(rows)
        if ix%5==0:print(ix,n,i,seen,net.model.loads,round(time.process_time()-cpu,3),flush=True)
        if a.until==ix+1:return
    check(seen==source['n'],'coverage')
    costs=db.execute('select sum(cpu),sum(wall) from observations').fetchone()
    db.close()
    print('complete',digest.hexdigest(),costs,time.process_time()-cpu,time.monotonic()-wall,
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('data','oracle','base','index','joint','out'):parser.add_argument(key,type=Path)
    parser.add_argument('--limit',type=int,default=61976)
    parser.add_argument('--batch',type=int,default=512)
    parser.add_argument('--until',type=int,default=0)
    main(parser.parse_args())
