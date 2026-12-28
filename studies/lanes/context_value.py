"""Counterfactual minimum *whole circuit* prices for edge encodings.

A reverse pass through the exact binary-tree dynamic program accounts for
the best downstream use of each intermediate wire. Holding the group
fixed, force every admissible mode orientation and allow both neighboring
subtrees and all other decisions to change. This also prices edge choices
which are absent in every optimal teacher trace.
"""
from exhaust import (load,get,connect,instance,raw,sha,Path,require,np,Counter,Search,library,
                     db_open,time,resource,argparse,zlib,json,code as base)
from moments import (describe,indices,cof,basis,DIM as LOCAL,bits,lru_cache)
from seams import trailing
import struct


DIM=LOCAL+48


def code():return sha(Path(__file__).read_bytes()+base().encode())


def outside(search):
    """Complementarity of minimum continuation and minimum use costs."""
    c=search.c
    remaining={u:np.full(len(arr),10000,dtype=np.int16) for u,arr in search.domains.items()}
    remaining[c.root][:]=0
    marginals={}
    for u in sorted(c.splits,reverse=True):
        base_=remaining[u]
        if not np.any(base_<10000):continue
        marginal=base_+search.cost[u]
        require(marginal.min()>=search.cost[c.root][0] and marginal.max()<255,'invalid min marginal')
        marginals[u]=marginal
        for a,b in c.splits[u]:
            _,_,through=search.branches[a,b]
            full=through+base_[:,None,None]
            for v,reduce in [(a,(0,2)),(b,(0,1))]:
                other=full.min(axis=reduce)-search.cost[v]
                np.minimum(remaining[v],other,out=remaining[v])
    return marginals


@lru_cache(65536)
def restrict(d,fn,u,pattern):
    if u==0:return fn
    i=trailing(u)
    new=cof(d,fn,i)[pattern>>i&1]
    return restrict(d,new,u^(1<<i),pattern)


def boundary(c,u,mode):
    """Two output functions obtained with a wire fixed to zero or one."""
    table=c.functions[mode]
    return (restrict(c.d,table,u,0),restrict(c.d,table,u,trailing(c.outputs[u][mode])))


def histogram(d,edges):
    unit=basis(d)[0]
    groups=[(unit^(a|b),a&~b,b&~a,a&b) for a,b in edges]
    out=np.asarray([[[(v&w).bit_count() for v in x for w in y] for y in groups]
                    for x in groups],dtype=np.float32)
    return out/(1<<d)


def view(c,u,active,inner):
    n=len(active)
    stats=np.zeros((n,n,DIM),np.float32)
    stats[:,:,:LOCAL]=inner
    # The model scales total cost using the size of the full tree.
    stats[:,:,49]=c.root.bit_count()*.25
    pairs=[boundary(c,u,i) for i in active]
    unit=c.unit
    stats[:,:,52:68]=histogram(c.d,pairs)
    pins=indices(c.root^u)
    full=[p for i in range(c.count) for p in boundary(c,u,i)]
    # Polarity-invariant outer context and impact on each consumer.
    for j,(a,b) in enumerate(pairs):
        values=[]
        for op in (a,b):
            distances=[min((op^z).bit_count(),(unit^op^z).bit_count()) for z in full]
            touch=[(x^y).bit_count() for x,y in (cof(c.d,op,p) for p in pins)]
            values.extend((sum(distances)/len(distances),max(distances),sum(touch)/len(pins),max(touch)))
        stats[j,:,68:76]=np.asarray(values)/(1<<c.d)
    stats[:,:,76:84]=stats[:,:,68:76].transpose(1,0,2)
    responses=[histogram(c.d,[cof(c.d,a^b,k) for a,b in pairs]) for k in pins]
    stats[:,:,84:100]=np.mean(responses,axis=0)
    return stats


def convert(r,q,lib):
    c=instance(r)
    dp=Search(c,'exact',lib,7500000)
    t=dp.solve(save=True)
    require(t['trace']==q['exact']['trace'],'tree change')
    values=outside(dp)
    best=t['cost']
    result=[]
    for u in sorted(values):
        if u==c.root:continue
        ids=indices(c.active[u])
        local=describe(c,u,ids)
        x=view(c,u,ids,local)
        y=values[u]
        g=dp.cost[u]
        require(list(g)==q['values'][str(u)]['values'],'changed teacher')
        # Identity of all forced subproblems, independent of tie choices.
        if any(v['group']==u for v in t['trace']):require(y.min()==best,'optimal edge priced out')
        result.append((u,x,y,g))
    return result


def stream(parts):
    blocks=[]
    for u,x,t,v in parts:
        blocks.extend((bytes((u,len(x))),x.astype('<f2').tobytes(),t.astype('u1').tobytes(),
                       v.astype('u1').tobytes()))
    return zlib.compress(b''.join(blocks),3)


def unpack(data):
    view=memoryview(zlib.decompress(data))
    p=0
    result=[]
    while p<len(view):
        u,n=view[p:p+2]
        p+=2
        a=n*n*DIM
        x=np.frombuffer(view,dtype='<f2',count=a,offset=p).reshape(n,n,DIM)
        p+=a*2
        w=1<<(n-1)
        t=np.frombuffer(view,dtype='u1',count=2*w,offset=p)
        p+=len(t)
        result.append((u,x,t[:w],t[w:]))
    require(p==len(view),'array alignment')
    return result


def database(book,path):
    return db_open(path,dict(engine=code(),parents=sha(raw(book))))


def run(a):
    book=load(a.book)
    src=connect(book,a.labels)
    lib=library()
    dst=database(book,a.out)
    for k in a.fold:
        totals=Counter()
        tick=time.process_time()
        for i,r in enumerate(book['parts'][k][:a.end]):
            if i%a.lanes!=a.lane:continue
            prev=dst.execute('select parent,item from attempts where fold=? and idx=?',(k,i)).fetchone()
            if prev:
                require(prev[0]==r['digest'],'record identity')
                data=unpack(prev[1])
            else:
                item=get(src,k,i,r)
                require(item is not None,'missing teacher')
                data=convert(r,item,lib)
                blob=stream(data)
                require(stream(unpack(blob))==blob,'compression')
                with dst:dst.execute('insert into attempts values(?,?,?,?)',(r['digest'],k,i,blob))
            totals.update(parents=1,groups=len(data),scores=sum(len(v[2]) for v in data),
                        zero=sum(int(y[0])-int(min(y)) for u,x,y,g in data),
                        myopic=sum(int(y[g.argmin()])-int(min(y)) for u,x,y,g in data),
                        conflict=sum(min(y[g==min(g)])>min(y) for u,x,y,g in data))
            if totals['parents'] in (2,100) or totals['parents']%500==0:
                print(k,i,dict(totals),round(time.process_time()-tick,2),flush=True)
        print('complete',k,dict(totals),resource.getrusage(0).ru_maxrss,round(time.process_time()-tick,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','labels','out'):p.add_argument(k,type=Path)
    p.add_argument('--fold',choices=['train','selection'],nargs='+',default=['selection','train'])
    p.add_argument('--end',type=int)
    p.add_argument('--lanes',type=int,default=1)
    p.add_argument('--lane',type=int,default=0)
    run(p.parse_args())
