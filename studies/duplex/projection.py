"""Residual semantics of a partially written, shared two-output circuit.

For every available reference, report which instructions can still be
satisfied when each unwritten subtree can implement ANY function. The
same scalar assignment must work on all eight data rows and both roots.
The relaxation is necessary for every prefix and exact on termination.
"""
from scribe import (Path,np,sha,raw,json,require,read,restore,unpack,pack,assignments,
          training,Program,truth,Spectrum,Instantiated,validate,torch,cpu,resource,Counter,
          argparse,challenge,CELLS,PIN_LIMIT,code as policy,Machine,STEPS,START,END,NT,META,
          BLOCK,PIN,WIRE,NODE,ARGS,alphabet,decode,outcome_set,stream,condition,open_net,
          time,read_corpus,nn,F,Scribe,describe,math,os,save_file,safe_open)
from capabilities import C,ptr,HERE,Rule,invert
from language import FEES
from functools import lru_cache
from itertools import product
import sqlite3,zlib,io


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'projection.cpp').read_bytes()+
        (HERE/'hinge.cpp').read_bytes()+policy().encode())


@lru_cache(1)
def native():
    f=C.CDLL(str(HERE/'_projection.so')).frontier_dag
    f.argtypes=[C.c_int]*4+[C.c_void_p]*4
    f.restype=C.c_int
    return f


def frontier(modes,x,traces=False):
    require(0<len(modes)<=64 and all(len(t)==2 and all(0<=i<=255 for i in t)
            for t in modes),'mode list')
    require(x.dtype==np.uint8 and x.ndim==2 and 0<=x.shape[1]<=STEPS+1 and len(x)>0,'symbols')
    q=np.array(modes,np.uint8)
    size=x.shape if traces else (len(x),)
    meta=np.empty((*size,META),np.uint8)
    options=np.empty((*size,NT),np.uint64)
    n=native()(len(x),len(q),x.shape[1],int(traces),*ptr(q,x,meta,options))
    require(n==len(x),f'ill-formed input {n}/{len(x)}')
    return meta,options


def apply(k,v):
    if k==0:return v[0]&v[1]
    if k==1:return v[0]^v[1]
    return v[1]^(v[0]&(v[1]^v[2]))


def choices(m):
    if m.ready:return [END]
    return list(range(BLOCK))+(list(range(BLOCK,PIN)) if len(m.gates)+len(m.stack)<CELLS else [])+(
           [PIN] if m.pins<PIN_LIMIT else [])+list(range(WIRE,WIRE+2*m.pins))+list(range(NODE,NODE+2*len(m.gates)))


def enumerate_reference(m,modes):
    # Evaluate completed DAG nodes directly. For each incomplete gate,
    # try all assignments to its missing arguments. Combine results one
    # data row at a time. A fresh pin may choose one of two constants.
    possible=np.zeros(NT,np.uint64)
    patterns=[]
    for j,(y,n) in enumerate(modes):
        d=Rule(0,y,n,0,0)
        if n:
            for v in (d,invert(d)):patterns.append((j,v.emit,v.transition,255,255))
        else:
            patterns.extend([(j,y,0,15,15),(j,y,255,240,240),(j,y,0,255,0)])
    for setting in range(1<<m.pins):
        value=[0,170,204,240]+[255*((setting>>i)&1) for i in range(PIN_LIMIT)]
        def get(k):return value[k>>1]^(255*(k&1))
        for op,*args in m.gates:value.append(apply(op,list(map(get,args))))
        def allows(t,lo,hi,care):
            return not (care&((t&~hi)|(~t&~lo)))
        for token in choices(m):
            if token==END:inputs=[(get(m.roots[1]),)]
            elif token<BLOCK:inputs=[(get(token),)]
            elif token<PIN:inputs=[(0,255)]
            elif token==PIN:inputs=[(0,),(255,)]
            else:inputs=[(get(token-WIRE+8),)]
            for solved in inputs:
                items=set(solved)
                for op,args in reversed(m.stack):
                    k=(op-BLOCK)//2
                    prior=tuple(map(get,args))
                    columns=[items]+[(0,255)]*(ARGS[k]-len(args)-1)
                    out=set(apply(k,prior+a)^(255*(op&1)) for a in product(*columns))
                    # If some bit can be both values it can be set
                    # independently of the other rows in this relaxation.
                    lo=hi=0
                    for v in out:lo|=255^v;hi|=v
                    items={hi,255^lo}
                may0=may1=0
                for v in items:may0|=255^v;may1|=v
                if not m.roots:
                    yl=yh=255;nl,nh=may0,may1
                else:
                    yl,yh=may0,may1
                    nh=get(m.roots[0]);nl=255^nh
                mask=0
                for j,y,n,cy,cn in patterns:
                    if allows(y,yl,yh,cy) and allows(n,nl,nh,cn):mask|=1<<j
                possible[token]|=np.uint64(mask)
    return possible


def audit(modes,x,s,z,count):
    native()
    rng=np.random.default_rng(422137)
    total=0
    small=rng.choice(len(x),min(count,len(x)),replace=False)
    for it,j in enumerate(small):
        a=x[j]
        end=int((a!=END).sum())
        i=int(rng.integers(end+1))
        if it%7==0:i=end
        if it%13==0:i=0
        m=Machine()
        for k in a[:i]:m.step(int(k))
        ctx,h=frontier(modes,a[None,:i].copy())
        require(tuple(ctx[0])==m.context()==tuple(s[j,i]),'context')
        expected=enumerate_reference(m,modes)
        require(np.array_equal(expected,h[0]),f'different frontier at {j} {i} {np.nonzero(h[0]^expected)}')
        if m.ready:require(int(h[0,END])==int(z[j]),'final mismatch')
        total+=len(choices(m))*len(modes)*(1<<m.pins)
    return total


def tasks(z):
    return (z.astype(np.uint64)<<np.arange(z.shape[1],dtype=np.uint64)).sum(1,dtype=np.uint64)


def report(a):
    torch.set_num_threads(1)
    start=time.process_time()
    (x,s,z,y),train,dev,meta=read_corpus(a.corpus)
    x,s,z=x.numpy(),s.numpy(),tasks(z.numpy())
    modes=meta['modes']
    require(len(modes)<=32 and (z!=0).all(),'compressed format')
    n=a.limit or len(x)
    require(0<n<=len(x) and a.chunk>=1,'length')
    counts=audit(modes,x,s,z,a.checks)
    print('independent',counts,a.checks,'cpu',round(time.process_time()-start,3),flush=True)
    db=sqlite3.connect(a.output)
    cfg=dict(code=code(),corpus=sha(a.corpus.read_bytes()),n=n,batch=a.chunk,
             domain=modes,tokens=alphabet(),dtypes=['uint32'])
    db.executescript('create table if not exists meta(id integer primary key, spec blob);'
                     'create table if not exists data(i integer primary key, rows integer, sha text, v blob);')
    with db:db.execute('insert or ignore into meta values(1,?)',(raw(cfg),))
    require(db.execute('select spec from meta').fetchone()[0]==raw(cfg),'mismatched trace data')
    steps=pruned=syntax=0
    atoms=np.arange(len(modes),dtype=np.uint64)
    digests=[]
    for i in range(0,n,a.chunk):
        sel=slice(i,min(i+a.chunk,n))
        y=x[sel]
        use=y!=END
        length=int(use.sum(1).max())+1
        q=np.ascontiguousarray(y[:,:length])
        item=db.execute('select sha,v from data where i=?',(i,)).fetchone()
        if item is None:
            h,v=frontier(modes,q,True)
            rows,cols=np.nonzero(use)
            need=z[sel]
            require(np.array_equal(h[rows,cols],s[sel][rows,cols]),'control mismatch')
            require(((v[rows,cols,q[rows,cols]]&need[rows])==need[rows]).all(),'teacher ruled out')
            require(np.all(v[np.arange(len(y)),use.sum(1),END]==need),'capability mismatch')
            # Variable-length rows and a single 32-bit capability set
            # per token. No teacher path is accessed at generation time.
            buf=v[rows,cols].astype('<u4').tobytes()
            digest=sha(buf)
            with db:db.execute('insert into data values(?,?,?,?)',
                         (i,len(y),digest,zlib.compress(buf,1)))
        else:
            digest,v=item
            buf=zlib.decompress(v)
            require(sha(buf)==digest,'corrupt chunk')
        digests.append(digest)
        table=np.frombuffer(buf,'<u4').reshape(-1,NT)
        ns=use.sum(1)
        require(len(table)==ns.sum(),'corrupt trace count')
        target=np.repeat(z[sel],ns)
        steps+=len(table)
        ctx=s[sel][use].astype(np.int32)
        syntax+=int((8+6*((ctx[:,3]+ctx[:,5])<CELLS)+(ctx[:,4]<PIN_LIMIT)
                            +2*(ctx[:,4]+ctx[:,5])).sum())
        pruned+=int((table&target[:,None]==target[:,None]).sum())
        if i%4096==0:
            print(i,steps,syntax,pruned,round(time.process_time()-start,2),
                 resource.getrusage(0).ru_maxrss,flush=True)
        if a.pause and i>=a.pause:return
    print('complete',n,sha(raw([cfg,digests])),steps,syntax,pruned,
          round(time.process_time()-start,3),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('corpus',type=Path)
    p.add_argument('output',type=Path)
    for key,val in dict(limit=0,chunk=256,checks=64,pause=0).items():
        p.add_argument('--'+key,type=int,default=val)
    report(p.parse_args())

