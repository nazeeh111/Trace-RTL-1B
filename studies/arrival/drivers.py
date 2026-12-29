"""Learn to anticipate electrical bottlenecks without access to a netlist.

Build a small set of driver tokens in the *unmapped* graph. Keep both
heavy fanout and paths through reconvergent sources. A frozen differentiable
model supplies its own adjoints. STA observations of physical loads are
held separately as training targets, never selection features.
"""
from timing_net import (Path,sha,raw,require,Graph,features,score,load,decode,cpu,
          Counter,torch,np,math,sqlite3,zlib,json,HEADS,fold,resource,argparse,
          nn,F,store,read,replace,quantized,Quantized,source,code as timing)
from pathgrad import DIM
from collections import defaultdict
from time import monotonic


def code():return sha(Path(__file__).read_bytes()+timing().encode())


def scope(g,x,e,critical,slews,cost,k):
    # Reachability is purely structural. No port labels or selected
    # library gates are used here. A private pin order cannot leak a tag.
    n=len(x)
    m=g.n
    first=m+1
    require(len(g.gates)==n and n>first,'empty driver pool')
    inc=e[first:,:2]
    outdegree=np.bincount(inc.ravel(),minlength=n)
    np.add.at(outdegree,np.array(g.out)>>1,1)
    # Look one level ahead along both polarities. A low-fanout logic gate
    # can be absorbed, presenting its sinks to an earlier driver.
    child=np.repeat(np.arange(first,n),2)
    parent=inc.ravel()
    loads=np.where(outdegree>1,outdegree,0)
    high=np.zeros(n,dtype=np.float32)
    np.maximum.at(high,parent,loads[child])
    all_loads=np.bincount(parent,weights=outdegree[child],minlength=n)
    low=np.bincount(parent,weights=outdegree[child]==1,minlength=n)
    critical_children=np.bincount(parent,weights=critical[child],minlength=n)
    impact=critical*slews
    strongest=np.zeros(n,dtype=np.float32)
    np.maximum.at(strongest,parent,impact[child])
    early=np.minimum(np.maximum(x[:,8],0.),3.)
    late=np.minimum(np.maximum(x[:,9],0.),3.)
    horizon=early+late
    support=outdegree+.5*np.sqrt(all_loads)+.2*high
    ranks=[support,impact,x[:,11]+critical*early,high+outdegree*.1+critical_children,late+critical]
    ordering=np.stack([np.argsort(-t,kind='stable')[:k] for t in ranks],axis=1).flatten()
    # Require one real gate, even for a very small program. Primary inputs
    # are useful too, because mapping can create an inverter at a port.
    vs=list(dict.fromkeys([1+g.n,*map(int,ordering)]))[:k]
    if len(vs)<k:vs.extend([vs[0]]*(k-len(vs)))
    take=np.array(vs)
    z=np.stack([outdegree/32.,high/32.,np.log1p(all_loads)/4.,low/32.,
          critical_children,critical,slews*5.,cost,impact*6.,strongest*6.,
          support/32.,horizon],axis=1)
    prev=np.maximum(e[take,:2],0)
    near=np.concatenate((x[:,[0,1,5,8,9,11,12,14]],z[:,[0,1,2,4,5,6,7]]),axis=1)
    context=near[prev].max(1)
    context[e[take,0]<0]=0
    local=np.concatenate((x[take],z[take],context),axis=1).astype(np.float32)
    global_=np.concatenate([np.array([math.log(n)/8.,m/128.,len(g.out)/64.,
                early.max(),late.max(),x[:,8].mean(),np.log1p((outdegree>8).sum())/3.]),
                np.count_nonzero(outdegree[:,None]>np.array([1,2,4,8,16,32]),0)/math.sqrt(n),
                [outdegree.max()/64.,impact.sum(),impact.max(),np.quantile(critical,.95)]])
    require(np.isfinite(local).all() and np.isfinite(global_).all(),'features')
    return local,global_.astype(np.float32)


def summarize(model,graphs,k):
    require(8<=k<=128 and len(graphs)>0,'token budget')
    y,a,d,adj,v=score(model,graphs,'rtl',True)
    proxy=score(model,graphs,'proxy')
    shape=score(model,graphs,'placed')
    records=[]
    for j,g in enumerate(graphs):
        first=0 if j==0 else int(v.ends[j-1])
        last=int(v.ends[j])
        data=[t[first:last].detach().numpy() for t in (v.x,v.edges,adj,d,a)]
        data[1]=np.where(data[1][:,:2]<0,-1,data[1][:,:2]-first)
        matrix,info=scope(g,*data,k)
        guesses=np.array([proxy[j],y[j],shape[j]],np.float32)
        context=np.concatenate([info,np.log(np.maximum(guesses,.0001)).reshape(-1)])
        records.append((matrix,context,guesses))
    return records


def signature(v):
    return sha(raw([list(t.shape) for t in v])+b''.join(t.astype('<f4').tobytes() for t in v))


def encode(v):
    q=raw([list(t.shape) for t in v])+b'\n'+b''.join(t.astype('<f4').tobytes() for t in v)
    return zlib.compress(q,5)


def unpack(b):
    sizes,p=zlib.decompress(b).split(b'\n',1)
    result=[]
    for shape in json.loads(sizes):
        n=int(np.prod(shape))*4
        result.append(np.frombuffer(p[:n],dtype='<f4').reshape(shape))
        p=p[n:]
    require(not p and len(result)==3,'cache')
    return result


def begin(path,model,k):
    d=sqlite3.connect(path,timeout=60)
    d.execute('pragma journal_mode=wal')
    d.execute('create table if not exists data(h text primary key,p text,tag text,sig text,features blob)')
    d.execute('create table if not exists meta(id text primary key,config blob)')
    cfg=raw(dict(code=code(),teacher=sha(model.read_bytes()),count=k))
    with d:d.execute("insert or ignore into meta values('set',?)",(cfg,))
    require(d.execute("select config from meta where id='set'").fetchone()[0]==cfg,'stale cache')
    return d


def readonly(f):
    d=sqlite3.connect(f.resolve().as_uri()+'?mode=ro',uri=True,timeout=60)
    d.execute('begin')
    return d


def build(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=cpu()
    start=monotonic()
    d=begin(a.out,a.model,a.count)
    teacher=load(a.model)[0]
    z=Counter()
    for tag,path,stop in a.dataset:
        src=readonly(Path(path))
        ids={q for q,blob in src.execute('select tag,settings from list')
                 if json.loads(blob)[0]==source()}
        require(ids,'stale measurement table')
        buffer=[]
        def commit():
            if not buffer:return
            rows=summarize(teacher,[g for _,_,g in buffer],a.count)
            with d:
                for (h,p,g),v in zip(buffer,rows,strict=True):
                    d.execute('insert into data values(?,?,?,?,?)',(h,p,tag,signature(v),encode(v)))
                    z.update(cached=1,nodes=len(g.gates))
            if z['cached']%256<len(buffer) or z['cached']==len(buffer):
                print(tag,dict(z),round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)
            buffer.clear()
        for i,p,q,h,g in src.execute('select * from circuits where idx<? order by idx,h',(int(stop),)):
            require(q==fold(p),'parent')
            old=d.execute('select p from data where h=?',(h,)).fetchone()
            if old:
                require(old[0]==p,'duplicate parent')
                z['already']+=1
                continue
            buffer.append((h,p,decode(g,h)))
            if len(buffer)==a.batch:commit()
        commit()
        src.close()
    print('done',dict(z),round(cpu()-t,4),round(monotonic()-start,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--dataset',nargs=3,action='append',required=True,metavar=('TAG','DATABASE','LIMIT'))
    for k,v in dict(count=24,batch=16).items():p.add_argument('--'+k,type=int,default=v)
    build(p.parse_args())
