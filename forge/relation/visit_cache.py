"""Cache only compact observations, target sets and frozen trunk predictions."""
from visit import version,unpack,digest,torch,Policy,sha,sqlite3,Path,Counter,defaultdict,json,zlib,time,shutil,resource
from mismatch import encode,distance,Empty,signature,np,PURE
import argparse

def code():
    return digest(Path(__file__).read_bytes()+signature().encode()+version().encode())

def inputs(x,d,scores):
    return np.concatenate((x[...,PURE],d,scores[...,None]),axis=-1).astype(np.float16)

@torch.inference_mode()
def collect(blob,teacher,stride):
    rows=defaultdict(list);t=Counter()
    for i,(_,_,_,p,d,h,costs,root) in enumerate(unpack(blob)):
        t['original']+=1
        if d<0 and stride>1 and int(digest(repr(p).encode())[:8],16)%stride:continue
        n=len(p.inputs)
        rows[n].append((p,d,h,costs,root))
        t.update(retained=1,unknown=int(d<0),tokens=2*n,actions=5*n*(n-1)//2)
    for n,part in sorted(rows.items()):
        for j in range(0,len(part),96):
            vals=part[j:j+96]
            a=5*n*(n-1)//2
            batch=[(p.inputs,p) for p,_,_,_,_ in vals]
            x=encode(batch,Empty())
            d=distance(batch)
            logits=teacher.net(torch.from_numpy(x),n).numpy()
            data=inputs(x,d,logits)
            if not np.isfinite(data).all():raise ArithmeticError('feature precision')
            targets=np.stack([np.frombuffer(costs,np.uint8) for _,_,_,costs,_ in vals])
            if targets.shape!=(len(vals),a):raise ValueError('action count')
            labels=np.array([[k,h,root] for _,k,h,_,root in vals],np.int8)
            if not ((targets.min(1)==255)==(labels[:,0]<0)).all():raise ValueError('oracle')
            yield n,j,len(vals),zlib.compress(data.tobytes()+targets.tobytes()+labels.tobytes(),1)
    yield 0,0,0,t

def decode(n,b,buf):
    raw=zlib.decompress(buf)
    size=b*n*(n-1)*5//2
    m=2*(len(PURE)+29)*size
    if len(raw)!=m+size+3*b:raise ValueError('cache shape')
    def load(typ,offset,count):return torch.from_numpy(np.frombuffer(raw,typ,count=count,offset=offset).copy())
    return (load(np.float16,0,m//2).reshape(b,-1,len(PURE)+29),load(np.uint8,m,size).reshape(b,-1),
            load(np.int8,m+size,3*b).reshape(b,3))

def build(args):
    torch.set_num_threads(1)
    if not 1<=args.stride<=32:raise ValueError('sampling')
    if shutil.disk_usage(args.out.parent).free<2<<30:raise OSError('space')
    net=Policy(args.base)
    db=sqlite3.connect(args.out,timeout=90)
    db.executescript('''
    create table if not exists meta(code text,setup text);
    create table if not exists progress(fold text,lo int,tag text,stats text,cpu real,wall real,primary key(fold,lo));
    create table if not exists blocks(fold text,lo int,n int,j int,b int,key text,data blob,primary key(fold,lo,n,j));
    create table if not exists complete(fold text primary key,keys text);
    ''')
    src=sqlite3.connect(f'file:{args.source}?mode=ro',uri=True,timeout=90)
    v,opts=src.execute('select * from settings').fetchone()
    if v!=version():raise ValueError('source version')
    settings=code(),json.dumps(dict(training=json.loads(opts),base=sha(args.base),stride=args.stride),sort_keys=True)
    if not db.execute('select * from meta').fetchall():
        with db:db.execute('insert into meta values(?,?)',settings)
    if db.execute('select * from meta').fetchall()!=[settings]:raise ValueError('settings')
    newly=0
    for fold in ('dev','fit','mixed'):
        total=Counter()
        done={lo:k for lo,k in db.execute('select lo,tag from progress where fold=?',(fold,))}
        visited=[];before=0
        while True:
            row=src.execute('select lo,tag,data from visits where fold=? and lo=?',(fold,before)).fetchone()
            if not row:break
            lo,k,b=row
            if digest(b)!=k:raise ValueError('trace integrity')
            before+=json.loads(opts)['batch']
            visited.append(k)
            if lo in done:
                if done[lo]!=k:raise ValueError('changed input')
                continue
            t=time.process_time();w=time.monotonic()
            with db:
                for n,j,size,data in collect(b,net,args.stride if fold=='fit' else 1):
                    if n==0:
                        total.update(data)
                        db.execute('insert into progress values(?,?,?,?,?,?)',
                            (fold,lo,k,json.dumps(data,sort_keys=True),time.process_time()-t,time.monotonic()-w))
                    else:
                        db.execute('insert into blocks values(?,?,?,?,?,?,?)',(fold,lo,n,j,size,digest(data),data))
            newly+=1
            if newly%4==1:print(fold,lo,total['retained'],total['original'],round(time.process_time()-t,3),flush=True)
            if newly==args.until:return
        print('cached',fold,len(visited),dict(total),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        if done and set(done)-set(range(0,before,json.loads(opts)['batch'])):raise ValueError('extra cached rows')
        if not src.execute('select 1 from splits where fold=?',(fold,)).fetchone():
            if args.available:return
            raise ValueError('pending source')
        if before<json.loads(opts)[fold]:raise ValueError('incomplete fold')
        value=digest(repr(visited).encode())
        with db:db.execute('insert or ignore into complete values(?,?)',(fold,value))
        if db.execute('select keys from complete where fold=?',(fold,)).fetchone()!=(value,):raise ValueError('mismatch')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','base','out'):p.add_argument(k,type=Path)
    p.add_argument('--until',type=int,default=0)
    p.add_argument('--stride',type=int,default=5)
    p.add_argument('--available',action='store_true')
    build(p.parse_args())
