"""Score the same live states under three fixed trunks, once.

Read only the input descriptor, ignoring every target and diagnostic
feature, when computing these predictions. Store additional logits, not
another copy of the training data. The source block digest is part of
each output row. The entire fit/dev/test assignment is inherited.
"""
from visit_cache import decode,digest,code,sqlite3,json,time,Counter,defaultdict,shutil,torch,Path,zlib,resource
from cached_switch import Policy as Sparse,moments
from operand import Policy as Base,PURE,Empty
from package import sha
import numpy as np
import argparse

STEMS=('wide-scratch-327','c-coverage-222','switch-1b')
def stamp():
    return digest(Path(__file__).read_bytes()+code().encode()+Path(__file__).with_name('cached_switch.py').read_bytes())

def columns(x):
    if x.size(-1)<len(PURE):raise ValueError('descriptors')
    data=torch.zeros((*x.shape[:2],53))
    data[...,PURE]=x[...,:len(PURE)].half().float()
    return data

@torch.inference_mode()
def calculate(rows,small,big):
    values={};buckets=defaultdict(list);counts=Counter()
    for i,(_,n,_,b,key,record) in enumerate(rows):
        if digest(record)!=key:raise ValueError('input digest')
        x,_,_=decode(n,b,record)
        raw=columns(x)
        score=torch.empty((*x.shape[:2],3))
        score[:,:,0]=big.offline(raw,n)
        score[:,:,1]=small.net(raw,n)
        score[:,:,2]=torch.nan
        values[i]=(raw,score)
        route=big.tree(moments(raw))
        for j,target in enumerate(route.tolist()):
            buckets[target,n].append((i,j))
        counts.update(states=b,actions=b*raw.shape[1],tokens=2*n*b)
    before=big.loads
    for (expert,n),addresses in sorted(buckets.items()):
        for a in range(0,len(addresses),64):
            selected=addresses[a:a+64]
            raw=torch.stack([values[i][0][j] for i,j in selected])
            if not (big.tree(moments(raw))==expert).all():raise ArithmeticError('route')
            preds=big.logits(raw,n)
            for row,(i,j) in zip(preds,selected,strict=True):
                values[i][1][j,:,2]=row
    out=[]
    for i,(lo,n,j,b,key,_) in enumerate(rows):
        value=values[i][1].half()
        if not value.isfinite().all():raise ArithmeticError('nonfinite probability')
        buf=zlib.compress(value.numpy().tobytes(),1)
        out.append((lo,n,j,b,key,digest(buf),buf))
    counts.update(loads=big.loads-before,buckets=len(buckets))
    return out,counts

def run(args):
    torch.set_num_threads(1)
    if shutil.disk_usage(args.out.parent).free<1<<30:raise OSError('space')
    paths=[args.weights/(n+'.safetensors') for n in STEMS]
    small=Base(paths[1])
    big=Sparse(paths[2],paths[0],capacity=2)
    if not isinstance(small.decoder,Empty) or small.net.mode!='scratch':raise ValueError('compact mode')
    src=sqlite3.connect(f'file:{args.data}?mode=ro',uri=True,timeout=90)
    v,opts=src.execute('select * from meta').fetchone()
    if v!=code() or json.loads(opts)['base']!=sha(paths[0]):raise ValueError('training source')
    settings=(stamp(),opts,json.dumps({k:sha(q) for k,q in zip(STEMS,paths,strict=True)},sort_keys=True))
    db=sqlite3.connect(args.out,timeout=90)
    db.executescript('''
    create table if not exists meta(code text,settings text,models text);
    create table if not exists preds(fold text,lo int,n int,j int,b int,parent text,key text,buf blob,
             primary key(fold,lo,n,j));
    create table if not exists times(fold text,lo int,stats text,cpu real,wall real,primary key(fold,lo));
    create table if not exists complete(fold text primary key,src text);
    ''')
    if not db.execute('select * from meta').fetchall():
        with db:db.execute('insert into meta values(?,?,?)',settings)
    if db.execute('select * from meta').fetchall()!=[settings]:raise ValueError('cache configuration')
    k=0
    for fold in ('dev','fit','mixed'):
        done={(lo,n,j):parent for lo,n,j,parent in db.execute('select lo,n,j,parent from preds where fold=?',(fold,))}
        step=json.loads(opts)['training']['batch']
        size=json.loads(opts)['training'][fold]
        for lo in range(0,size,step*args.group):
            hi=min(size,lo+step*args.group)
            available=src.execute('select count(*) from progress where fold=? and lo>=? and lo<?',(fold,lo,hi)).fetchone()[0]
            if available!=len(range(lo,hi,step)):
                if args.available:return
                raise ValueError('missing inputs')
            if db.execute('select 1 from times where fold=? and lo=?',(fold,lo)).fetchone():
                keys=src.execute('select lo,n,j,key from blocks where fold=? and lo>=? and lo<?',(fold,lo,hi)).fetchall()
                if not all(done.get((l,n,j))==d for l,n,j,d in keys):raise ValueError('source changed')
                continue
            t=time.process_time();w=time.monotonic()
            rows=src.execute('select lo,n,j,b,key,data from blocks where fold=? and lo>=? and lo<? order by lo,n,j',(fold,lo,hi)).fetchall()
            values,stats=calculate(rows,small,big)
            with db:
                db.executemany('insert into preds values(?,?,?,?,?,?,?,?)',((fold,*v) for v in values))
                cpu=time.process_time()-t;wall=time.monotonic()-w
                db.execute('insert into times values(?,?,?,?,?)',(fold,lo,json.dumps(stats),cpu,wall))
            k+=1
            print(fold,lo,dict(stats),round(cpu,2),round(wall,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
            if args.until and k>=args.until:return
        marker=src.execute('select keys from complete where fold=?',(fold,)).fetchone()
        if marker is None:
            if args.available:return
            raise ValueError('unfinished source')
        with db:db.execute('insert or ignore into complete values(?,?)',(fold,marker[0]))
        if db.execute('select src from complete where fold=?',(fold,)).fetchone()!=marker:raise ValueError('source stamp')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--weights',type=Path,default=Path(__file__).resolve().parents[1]/'weights')
    p.add_argument('--group',type=int,default=24)
    p.add_argument('--available',action='store_true')
    p.add_argument('--until',type=int,default=0)
    a=p.parse_args()
    if not 1<=a.group<=32:raise ValueError('cache group')
    run(a)
