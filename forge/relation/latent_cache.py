"""Observe the last signed-literal layer before and after conditional execution.

Only the public, frozen policy and target-independent descriptors enter
the observation. Store two int8 vectors and scales per signed operand.
The difference is quantized independently so a small movement survives.
"""
from ensemble_cache import (columns,STEMS,Sparse,moments,digest,code,sqlite3,json,time,Counter,defaultdict,
                            torch,Path,zlib,resource,sha,decode,shutil,np,argparse)
import contextlib

CHANNELS=160
def version():
    return digest(Path(__file__).read_bytes()+code().encode()+b''.join(Path(__file__).with_name(f).read_bytes()
        for f in ('cached_switch.py','ensemble_cache.py')))

@contextlib.contextmanager
def capture(network):
    buf=[]
    handle=network.body[-1].register_forward_hook(lambda module,args,value:buf.append(value))
    try:yield buf
    finally:handle.remove()

@torch.inference_mode()
def observe(big,x,n):
    """Replay the same routing and ordering at inference as in training."""
    with big.lock:
        with capture(big.offline) as base:
            a=big.offline(x,n)
        if len(base)!=1 or base[0].shape!=(len(x),2*n,CHANNELS):raise ValueError('unexpected layer')
        y=base[0]
        if big.mode=='off':
            return a,a,torch.stack([y,torch.zeros_like(y)],2)
        route=big.tree(moments(x))
        if big.mode=='shuffle':route=(route+max(1,big.tree.k//3))%big.tree.k
        with capture(big.shell) as expert:
            b=big.logits(x,n)
        z=torch.empty_like(y)
        for key,part in zip(np.unique(route),expert,strict=True):
            ids=np.flatnonzero(route==key)
            if part.shape!=(len(ids),2*n,CHANNELS):raise ArithmeticError('routing')
            z[ids]=part
    return a,b,torch.stack([y,z-y],2)

def compress(x):
    scale=x.abs().amax(-1,keepdim=True).clamp_min(1.e-6)/127
    return (x/scale).round().clamp(-127,127).to(torch.int8),scale
def unpack(blob,b,n):
    a,bits=zlib.decompress(blob),b*4*n
    if len(a)!=bits*(CHANNELS+4):raise ValueError('latent width')
    def tensor(dtype,size,offset):
        return torch.from_numpy(np.frombuffer(a,dtype,count=size,offset=offset).copy()).view(b,2*n,2,-1)
    return tensor(np.int8,bits*CHANNELS,4*bits),tensor(np.float32,bits,0)

@torch.inference_mode()
def run_block(big,rows):
    slots=defaultdict(list)
    out=[];count=Counter()
    for i,(lo,n,j,b,key,blob) in enumerate(rows):
        if digest(blob)!=key:raise ValueError('input block')
        raw=columns(decode(n,b,blob)[0])
        route=big.tree(moments(raw))
        for k,m in enumerate(route):slots[n,int(m)].append((i,k))
        out.append((raw,torch.empty((b,2*n,2,CHANNELS),dtype=torch.int8),
                           torch.empty((b,2*n,2,1))))
        count.update(states=b,tokens=2*b*n)
    before=big.loads
    for (n,m),indices in sorted(slots.items(),key=lambda v:(v[0][1],v[0][0])):
        for i in range(0,len(indices),96):
            selected=indices[i:i+96]
            data=torch.stack([out[k][0][j] for k,j in selected])
            if not (big.tree(moments(data))==m).all():raise ArithmeticError('wrong route')
            a,b,h=observe(big,data,n)
            if not torch.isfinite(h).all():raise ArithmeticError('invalid features')
            q,s=compress(h)
            count.update(changed=int((a.argmax(1)!=b.argmax(1)).sum()),zero=int((q[:,:,1,:]==0).all(1).all(1).sum()))
            for ix,(k,j) in enumerate(selected):
                out[k][1][j]=q[ix]
                out[k][2][j]=s[ix]
    count.update(loads=big.loads-before)
    values=[]
    for (lo,n,j,b,key,_),(_,q,s) in zip(rows,out,strict=True):
        buf=zlib.compress(s.numpy().tobytes()+q.numpy().tobytes(),1)
        values.append((lo,n,j,b,key,digest(buf),buf))
    return values,count

def run(a):
    torch.set_num_threads(1)
    if not 1<=a.group<=24:raise ValueError('group')
    if shutil.disk_usage(a.out.parent).free<2<<30:raise OSError('capacity')
    paths=[a.weights/(n+'.safetensors') for n in STEMS]
    big=Sparse(paths[2],paths[0],capacity=1)
    db=sqlite3.connect(a.out,timeout=90)
    source=sqlite3.connect(f'file:{a.data}?mode=ro',uri=True)
    v,setup=source.execute('select * from meta').fetchone()
    if v!=code() or json.loads(setup)['base']!=sha(paths[0]):raise ValueError('source identity')
    identity=version(),setup,json.dumps({n:sha(f) for n,f in zip(STEMS,paths,strict=True)},sort_keys=True)
    db.executescript("""
    create table if not exists meta(code text,settings text,models text);
    create table if not exists activations(fold text,lo int,n int,j int,b int,parent text,key text,buf blob,
             primary key(fold,lo,n,j));
    create table if not exists times(fold text,lo int,stats text,cpu real,wall real,primary key(fold,lo));
    create table if not exists complete(fold text primary key,src text);
    """)
    if not db.execute('select 1 from meta').fetchone():
        with db:db.execute('insert into meta values(?,?,?)',identity)
    if db.execute('select * from meta').fetchall()!=[identity]:raise ValueError('cache identity')
    groups=0
    for fold in ('dev','fit','mixed'):
        limit=json.loads(setup)['training'][fold]
        step=json.loads(setup)['training']['batch']
        marker=source.execute('select keys from complete where fold=?',(fold,)).fetchone()
        if not marker:raise ValueError('unfinished source')
        for start in range(0,limit,a.group*step):
            t=time.process_time();w=time.monotonic()
            hi=min(limit,start+a.group*step)
            done={(lo,n,j):parent for lo,n,j,parent in db.execute(
                'select lo,n,j,parent from activations where fold=? and lo>=? and lo<?',(fold,start,hi))}
            rows=source.execute('select lo,n,j,b,key,data from blocks where fold=? and lo>=? and lo<? order by lo,n,j',
                                (fold,start,hi)).fetchall()
            if sorted({r[0] for r in rows})!=list(range(start,hi,step)):raise ValueError('source range')
            if any(done.get(r[:3],r[4])!=r[4] for r in rows):raise ValueError('changed input')
            todo=[r for r in rows if r[:3] not in done]
            if not todo:continue
            values,count=run_block(big,todo)
            with db:
                db.executemany('insert into activations values(?,?,?,?,?,?,?,?)',((fold,*r) for r in values))
                cpu=time.process_time()-t;wall=time.monotonic()-w
                db.execute('insert into times values(?,?,?,?,?)',(fold,min(v[0] for v in values),json.dumps(count),cpu,wall))
            print(fold,start,dict(count),round(cpu,2),round(wall,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
            groups+=1
            if a.until and groups>=a.until:return
        with db:db.execute('insert or ignore into complete values(?,?)',(fold,marker[0]))
        if db.execute('select src from complete where fold=?',(fold,)).fetchone()!=marker:raise ValueError('source stamp')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--weights',type=Path,default=Path(__file__).resolve().parents[1]/'weights')
    p.add_argument('--group',type=int,default=12)
    p.add_argument('--until',type=int,default=0)
    run(p.parse_args())
