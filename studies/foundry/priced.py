"""Recover the unpriced graphs behind measurements and encode their paths.

Features are functions only of a candidate graph. A bound, hash-checked
timing model supplies a fixed prior, and the Jacobian of each predicted
delay with respect to node delays gives the relevance of each segment.
"""
from choices import (Path,sqlite3,read,raw,sha,np,cpu,torch,boot,json,Counter,require,digest,argparse,
      resource,open_read,restore,fetch,library,options,validate,stamp,collecting)
from rollouts import all_codes,tree
import lanes
import io
import os
from collections import defaultdict
import time


def code():return sha(Path(__file__).read_bytes()+(lanes.code()+collecting()).encode())


def decode(r,row,lib):
    v=restore(row)
    width=row['width']
    baseline=dict(all_codes(v,width,'free',lib))
    pool={}
    memo={}
    require(sha(raw(r['proposals']))==r['choices'],'list mismatch')
    for p in r['proposals']:
        if 'form' in p:
            key=bytes.fromhex(p['form'])
            if key not in memo:memo[key]=list(options(v,width,key))
            g,_,receipt=next(e for e in memo[key] if e[1]==p['layout'])
            require(raw(receipt)==raw(p['pins']),'changed opcode assignment')
        else:g=baseline[p['reference']].graph(width,tree(width-1,'2'))
        h=sha(g.binary())
        require(h==p['graph'] and list(g.score())==p['raw'],'changed candidate')
        pool[h]=g
    require(set(pool)==set(r['prices']),'changed option set')
    validate(v,width,pool)
    return pool


def encode(pool,model,measurements):
    outputs=lanes.encode(pool,model)
    b,x,counts=zip(*(outputs[k] for k in pool),strict=True)
    labels=[measurements[k] for k in pool]
    y=np.array([[r['area'],2.-r['slack']] for r in labels],np.float32)
    data=dict(x=np.stack(x),base=np.stack(b),score=np.asarray(counts,np.float32),labels=y,
             identity=np.array([np.frombuffer(bytes.fromhex(h),np.uint8) for h in pool]))
    require(np.isfinite(data['x']).all() and (data['base']>0).all()
         and np.isfinite(y).all() and (y>0).all(),'features')
    buf=io.BytesIO()
    np.savez_compressed(buf,**data)
    return buf.getvalue()


def open_store(path,settings):
    d=sqlite3.connect(path,timeout=90)
    d.executescript('''
        pragma journal_mode=wal;
        create table if not exists meta(idx int primary key,settings blob);
        create table if not exists examples(idx int primary key,parent text unique,family text,
                            labels text,body blob,cpu real);
    ''')
    with d:d.execute('insert or ignore into meta values(0,?)',(raw(settings),))
    require(d.execute('select settings from meta where idx=0').fetchone()[0]==raw(settings),
            'different feature population')
    return d


def run(a):
    boot()
    data,cfg=open_read(a.ledger)
    book=read(a.book)
    require(cfg['book']==sha(raw(book)) and cfg['scope']=='train' and cfg['engine']==collecting()
       and cfg['technology']==stamp(),'unexpected source')
    model,meta=lanes.load(lanes.WEIGHT,'dequant')
    store=open_store(a.out,dict(code=code(),root=cfg,model=digest(lanes.WEIGHT),dequant=True))
    total=Counter()
    lib=library()
    print('ready',code(),meta['precision'],flush=True)
    for i in range(a.start,a.end,a.step):
        row=book['parts']['train'][i]
        label=row['digest']
        r=fetch(data,(label,'train',i))
        require(r and r['width']==row['width'] and r['parent']==label and
                r['family']==row['family'],'origin')
        pin=sha(raw([r['choices'],r['prices']]))
        old=store.execute('select parent,labels,cpu from examples where idx=?',(i,)).fetchone()
        if old:
            require(old[:2]==(label,pin),'receipt')
            elapsed=old[-1]
        else:
            t=cpu()
            pool=decode(r,row,lib)
            buf=encode(pool,model,r['prices'])
            elapsed=cpu()-t
            with store:store.execute('insert into examples values(?,?,?,?,?,?)',
                    (i,label,r['family'],pin,buf,elapsed))
        total.update(rows=1,cpu=elapsed,graphs=len(r['prices']))
        if total['rows']%8==1:print(i,dict(total),resource.getrusage(0).ru_maxrss,flush=True)
    print('complete',dict(total),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','ledger','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,step=1,end=256).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
