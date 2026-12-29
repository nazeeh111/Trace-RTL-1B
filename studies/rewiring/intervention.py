"""Intervene on any shared gate, and solve all of its consumers jointly.

The native implementation visits a cut once, then reuses both Boolean
cofactors to screen substitutions. Each signature simultaneously checks
the four data rows. Controller assignments may vary with the instruction,
never with the data bits. A Python interpreter checks emitted answers.
"""
from schema import (Network,HERE,raw,sha,require,composition,cpu,time,argparse,np,Counter,
        lru_cache,json,reference,outcome,resource,random,stamp,fetch,zlib,db_open,restore,
        starts,read,library,Path,AND,XOR,MUX,FEES,DELAY,dataclass,scalar,op,flip,variable,
        transform,semantic,basis,itertools,code as layout)
import ctypes as C

WIRE=3


def code():return sha(Path(__file__).read_bytes()+(HERE/'patch.cpp').read_bytes()+layout().encode())


@lru_cache(None)
def lib():
    mod=C.CDLL(str(HERE/'_patch.so'))
    for k,n in (('screen_edits',4),('assignment',2)):
        cmd=getattr(mod,k)
        cmd.argtypes=[C.c_int]*3+[C.c_void_p]*3+([C.c_int]+[C.c_void_p]*3 if n==4 else [C.c_void_p]*2)
        cmd.restype=C.c_int
    return mod


@lru_cache(128)
def commands(q,n,depth=1):
    ans=[]
    for j in range(n):
        vals=range(2*(3+q+j))
        ans.extend((j,WIRE,a,0,0) for a in vals)
        if depth:
            for a,b in itertools.combinations(range(2,len(vals)),2):
                if a//2==b//2 or 3<=a//2<q+3 and 3<=b//2<q+3:continue
                ans.append((j,AND,a,b,0))
                if a%2==0:ans.append((j,XOR,a,b,0))
            if depth>=2:
                for a in range(2,len(vals),2):
                    for b,c in itertools.permutations(range(2,len(vals)),2):
                        if len({a//2,b//2,c//2})<3:continue
                        if all(3<=v//2<q+3 for v in (a,b,c)):continue
                        ans.append((j,MUX,a,b,c))
    return np.asarray(ans,np.int32)


def data(task,net):
    s=np.ascontiguousarray(task.spec,np.uint32)
    require(s.shape==(task.rel.n,4) and s.shape[0]<=64 and net.q<=14,'local problem bounds')
    return s,np.asarray(net.rows,np.int32),np.asarray(net.outs,np.int32)


def screen(task,net,cmd):
    a,b,c=data(task,net)
    seq=np.ascontiguousarray(cmd,np.int32)
    require(seq.ndim==2 and seq.shape[1]==5 and len(seq)>0,'interventions')
    m=np.empty((len(seq),6),np.int32)
    h=np.empty(len(seq),np.uint64)
    total=lib().screen_edits(net.q,len(b),len(a),a.ctypes.data,b.ctypes.data,c.ctypes.data,
              len(seq),seq.ctypes.data,m.ctypes.data,h.ctypes.data)
    require(total>=0 and total==(m[:,0]==len(a)).sum(),'invalid support')
    return m,h


def assignment(task,net):
    a,b,c=data(task,net)
    masks=np.empty((1<<net.q,4),np.uint64)
    tables=np.empty(1<<net.q,np.uint16)
    count=lib().assignment(net.q,len(b),len(a),a.ctypes.data,b.ctypes.data,c.ctypes.data,
          masks.ctypes.data,tables.ctypes.data)
    require(count>=0,'invalid program')
    return masks,tables,count


def normalize(net,command=None):
    # Use one independent symbolic leaf per pin. Only constant identities,
    # complement propagation, common subexpressions and dead code vanish.
    high=65535
    leaves=[scalar(0),variable(0),variable(1)]+[scalar(2<<i) for i in range(net.q)]
    def w(v):return flip(leaves[v>>1],high) if v&1 else leaves[v>>1]
    for j,p in enumerate(net.rows):
        k,a,b,c=map(int,command[1:] if command is not None and j==command[0] else p)
        x=w(a)
        if k!=WIRE:x=op(('and','xor','mux')[k],high,x,w(b),w(c) if k==MUX else None)
        leaves.append(x)
    return transform(tuple(w(t) for t in net.outs),4)[0]


def expand(net,command):
    k,a,b,c,d=map(int,command)
    require(0<=k<len(net.rows),'missing hole')
    if a!=WIRE:
        seq=list(net.rows)
        seq[k]=(a,b,c,d)
        return Network(net.q,tuple(seq),net.outs)
    t=net.q+3+k
    def sub(v):
        if v>>1==t:return b^(v&1)
        return v-2 if v>>1>t else v
    return Network(net.q,tuple((x,sub(y),sub(z),sub(w)) for j,(x,y,z,w) in enumerate(net.rows) if k!=j),
               tuple(map(sub,net.outs)))


def bind(task,net,order=None):
    masks,tables,n=assignment(task,net)
    require(n==task.rel.n,'uncovered relation')
    select=[]
    for i in range(n):
        legal=np.flatnonzero((masks>>i)&1)
        require(len(legal)>0,'missing instruction')
        if order is None:j=legal[0]
        else:j=order(i,legal,select)
        require(j in legal,'infeasible instruction')
        select.append(int(j))
    controls=[sum(((select[u]>>(2+k))&1)<<j for j,u in enumerate(task.rel.indices))
                  for k in range(net.q)]
    cols=net.elaborate(task.rel.m,controls)
    block=task.rel.check(cols,tuple((j&3)<<4 for j in select))
    return block,select


def check_eval(task,net):
    masks,tables,n=assignment(task,net)
    u=task.spec
    flat=0
    for s in range(1<<net.q):
        cols=net.elaborate(0,[(s>>i)&1 for i in range(net.q)])
        x,y,z=[semantic(w,2,0)[0] for w in cols]
        require(x+16*y+256*z==tables[s],'output encoding')
        for p in range(4):
            good=0
            for i,obligation in enumerate(u[:,p]):
                d=int(obligation)
                if all((d>>(8*j+((x>>j)&1)+2*((y>>j)&1)+4*((z>>j)&1)))&1 for j in range(4)):good|=1<<i
            require(int(masks[s,p])==good,'coverage')
            flat|=good
    require(flat.bit_count()==n,'count')


def profile(a):
    from collections import defaultdict
    t=cpu()
    lib_=library()
    book=read(a.book)
    for k in a.codes:
        z=Counter()
        for i,r in enumerate(book['parts']['train'][a.start:a.end],a.start):
            task,block,plan,net,pins=starts(r,lib_,k)
            cmds=commands(net.q,len(net.rows),a.level)
            obs,h=screen(task,net,cmds)
            ok=np.flatnonzero(obs[:,0]==len(task.rel.rules))
            queue=Counter()
            legal={}
            for j in ok:
                key=normalize(net,cmds[j])
                if key==net or key.price()>net.price():continue
                legal.setdefault(key,int(j))
                queue[cmds[j,1]]+=1
            if i-a.start<a.verify:
                check_eval(task,net)
                rng=random.Random(999+i+1000*k)
                for j in rng.sample(range(len(cmds)),min(40,len(cmds))):
                    q=expand(net,cmds[j])
                    v,w,count=assignment(task,q)
                    require(h[j]==np.bitwise_or.reduce(v,axis=None) and count==obs[j,0],
                            'incorrect Boolean derivative')
                    z['checked']+=1
                for p in list(legal)[:12]:
                    bind(task,p)
                    z['interpreted']+=1
            best=min([net.price()]+[t.price() for t in legal])
            z.update(n=1,edits=len(cmds),covered=len(ok),distinct=len(legal),changed=bool(legal),
                cheap=best<net.price(),saved=net.price()-best,price=net.price(),deleted=queue[WIRE]>0)
            if i%24==0:print(i,k,dict(z),round(cpu()-t,3),flush=True)
        print(k,'run',dict(z),round(cpu()-t,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('book',type=Path)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=128)
    p.add_argument('--codes',nargs='+',type=int,default=[0,2])
    p.add_argument('--verify',type=int,default=2)
    p.add_argument('--level',type=int,default=1)
    profile(p.parse_args())
