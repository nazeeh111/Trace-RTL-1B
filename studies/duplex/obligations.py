"""Training traces and independent tests for the inverse prefix interpreter."""
from intent import (Path,np,sha,raw,json,require,torch,resource,Counter,argparse,code as generator,
        time,fee,defaultdict,dataclass,math,lru_cache,sqlite3,Library,Space,truth_set,masks,
        unpack_masks,header,OPS,ARITY,FEE,Macro,parse,kernel,product,ones,random,FULL,CAP,MAX)
from trident import C,ptr,HERE,operate,VARIABLES
import itertools
import struct
import io
import zlib

TAGS=('x','~x','y','~y','z','~z','p','0','1','&','~&','^','~^','?','~?','STOP','BEGIN')
PINS=5
STOP=15
BEGIN=16
LENGTH=12
WIDTH=8


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'residual.cpp').read_bytes()+generator().encode())


@lru_cache(1)
def backend():
    lib=C.CDLL(str(HERE/'_residual.so'))
    for k,n,m in [('traces3',5,6),('observe3',6,6),('invert3',2,3)]:
        f=getattr(lib,k)
        f.argtypes=[C.c_int]*n+[C.c_void_p]*m
        f.restype=C.c_int
    return lib


def encode(expr):
    result=[]
    inv=False
    for c in expr:
        if c=='~':
            inv=not inv
            continue
        result.append(TAGS.index(('~' if inv else '')+c))
        inv=False
    require(not inv and len(result)<=LENGTH,'program length')
    return result+[STOP]*(LENGTH-len(result))


def decode(series):
    row=list(map(int,series))
    end=row.index(STOP) if STOP in row else len(row)
    require(all(0<=x<STOP for x in row[:end]) and all(x==STOP for x in row[end:]),'opcode')
    form=''.join(TAGS[k] for k in row[:end])
    parse(form)
    return form


def packet(rows):
    require(all(0<len(t)<=CAP and all(0<k<=FULL for k in t) for t in rows),'demands')
    return masks(h for t in rows for h in tuple(t)+(0,)*(CAP-len(t))).reshape(len(rows),CAP,4)


def score(prefix,query,fee=MAX,pins=PINS,ignore=False,teacher=False):
    opcode='traces3' if teacher else 'observe3'
    require(query.dtype==np.uint64 and query.ndim==3 and query.shape[2]==4 and
            prefix.ndim==2 and prefix.dtype==np.uint8 and len(prefix)==len(query),'input')
    n,m,_=query.shape
    steps=prefix.shape[1]
    size=prefix.shape if teacher else (n,)
    context=np.empty((*size,WIDTH),np.uint8)
    usable=np.empty((*size,256),np.uint8)
    legal=np.empty(size,np.uint16)
    support=np.empty((n,4),np.uint64)
    args=[n,m,steps,fee,pins]+([] if teacher else [int(ignore)])
    count=getattr(backend(),opcode)(*args,*ptr(query,prefix,context,usable,legal,support))
    require(count==n,f'invalid {opcode} at {count}/{n}')
    return context,usable,legal,support


def projection(op,earlier,required):
    q=masks(earlier)
    y=masks([required])
    result=np.empty(4,np.uint64)
    ok=backend().invert3(op,len(earlier),*ptr(q,y,result))
    require(ok==1,'invalid residual')
    return int.from_bytes(result,'little')


def reference(op,known,target):
    """Tiny independent exhaustive check for a relational inverse."""
    inv=255*((op-9)&1)
    gate=(op-9)//2
    support=0
    head=[tuple(ones(u)) for u in known]
    if not head and gate in (1,2):
        # For parity the other input can cancel the first input.
        # For a selector its two data inputs may both equal the target.
        return FULL
    for value in range(256):
        valid=False
        for args in product(*head):
            for target_id in ones(target):
                t=target_id^inv
                if len(args)+1==ARITY[gate]:
                    valid=operate(gate,*args,value)==t
                elif gate==0:valid=any(value&x==t for x in range(256))
                else:
                    require(gate==2 and len(args)==1,'unhandled relation')
                    valid=any(operate(2,args[0],value,x)==t for x in range(256))
                if valid:break
            if valid:break
        if valid:support|=1<<value
    return support


def checks(seed=2901):
    rng=random.Random(seed)
    def random_domain():
        return sum(1<<v for v in rng.sample(range(256),rng.randint(1,4)))
    calls=0
    for token in range(9,STOP):
        for earlier in range(ARITY[(token-9)//2]):
            for _ in range(10):
                x=tuple(random_domain() for i in range(earlier))
                y=random_domain()
                root=projection(token,x,y)
                require(root==reference(token,x,y),'inverse mismatch')
                calls+=1
    q=packet([(1<<170,),(1<<204,1<<240)])
    ctx,_,mask,_=score(np.zeros((2,0),np.uint8),q)
    require(mask[0]&1 and not mask[1]&1 and ctx[0,0]==BEGIN,'literal mask')
    return calls


def prove(prefix,q,tags):
    n=len(prefix)
    attrs,ctx,allowed,hit=score(prefix,q,teacher=True)
    require(np.array_equal(tags,hit),'forward support')
    for i in range(prefix.shape[1]+1):
        state,semantic,legal,support=score(np.ascontiguousarray(prefix[:,:i]),q)
        if i==prefix.shape[1]:
            require(np.array_equal(hit,support),'final program')
        else:
            require(np.array_equal(allowed[:,i],legal) and np.array_equal(attrs[:,i],state)
                       and np.array_equal(ctx[:,i],semantic),'prefix contains future information')
    return n


def read_ledger(path,lib):
    with np.load(path,allow_pickle=False) as bundle:
        x=bundle['q']
        y=bundle['labels']
        cfg=json.loads(bundle['cfg'].tobytes())
        split=bundle['split']
    require(cfg['code']==generator() and cfg['lib']==sha(lib.read_bytes()) and
            len(y)==len(x)==cfg['rows'] and x.shape==(len(y),CAP,4) and
            np.array_equal(split[y[:,0]],y[:,2]) and np.array_equal(split[y[:,1]],y[:,2]),
            'changed relation ledger')
    return x,y,cfg


def store_traces(a):
    torch.set_num_threads(1)
    t=time.process_time()
    proofs=checks()
    print('inverse checks',proofs,'cpu',time.process_time()-t,flush=True)
    lib=Library.read(a.lib)
    queries,labels,cfg=read_ledger(a.data,a.lib)
    # A separate generation run, after freezing the weights, is the
    # only place where the final fold will be scored.
    amounts=[np.flatnonzero(labels[:,2]==j) for j in (0,1)]
    if a.smoke:
        amounts=[x[::max(len(x)//a.smoke,1)][:a.smoke] for x in amounts]
    take=np.concatenate(amounts)
    config=dict(code=code(),lib=cfg['lib'],data=sha(a.data.read_bytes()),smoke=a.smoke,
          sizes=list(map(len,amounts)),n=len(take),examples=sha(take.tobytes()),tags=TAGS,
          budget=MAX,pins=PINS,batch=a.chunk)
    ident=sha(raw(config))
    print(ident,config,flush=True)
    d=sqlite3.connect(a.out)
    d.executescript('create table if not exists profile(id integer primary key, meta blob);'
                    'create table if not exists packets(i integer primary key, count integer, '
                    'digest text, valueset blob);')
    with d:d.execute('insert or ignore into profile values(1,?)',(raw(config),))
    require(d.execute('select meta from profile').fetchone()[0]==raw(config),'resume')
    steps=0;copied=0
    for j in range(0,len(take),a.chunk):
        part=take[j:j+a.chunk]
        selected=labels[part,1]
        answers=[lib.rows[i].form for i in selected]
        y=np.array([encode(x) for x in answers],np.uint8)
        q=queries[part]
        z=lib.language[selected]
        steps+=int((y!=STOP).sum())
        current=d.execute('select digest,valueset from packets where i=?',(j,)).fetchone()
        if current:
            after=zlib.decompress(current[1])
            require(sha(after)==current[0],'corrupt packet')
            copied+=1
            continue
        ctx,s,legal,support=score(y,q,teacher=True)
        require(np.array_equal(support,z) and all(decode(k)==word for k,word in zip(y,answers)),
                'forward step')
        if j%32768==0:
            prove(y[:64],q[:64],z[:64])
            print(j,steps,round(time.process_time()-t,2),resource.getrusage(0).ru_maxrss,flush=True)
        # Store using unsigned byte views for portable non-pickle transport.
        buf=io.BytesIO()
        np.savez(buf,ix=part,y=y,q=q.view(np.uint8),tag=z.view(np.uint8),
                 attrs=ctx,semantic=s,legal=legal,price=lib.table[selected,0])
        binary=buf.getvalue()
        with d:d.execute('insert into packets values(?,?,?,?)',(j,len(part),sha(binary),zlib.compress(binary,1)))
        if a.pause and j>=a.pause:return
    print('complete',ident,steps,copied,round(time.process_time()-t,2),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('lib','data','out'):p.add_argument(k,type=Path)
    for k,v in dict(smoke=0,pause=0,chunk=2048).items():p.add_argument('--'+k,type=int,default=v)
    store_traces(p.parse_args())
