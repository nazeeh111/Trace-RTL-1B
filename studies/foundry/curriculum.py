"""Teach direct generation from the strongest symbolic constructions.

Use only training requests, never any measured panel results. Remove
duplicates and withhold every demand mask (even if opcode layout or
flags differ) that belongs to either reserved synthetic population.
One internal development family also stays out of gradient updates.
Teacher programs can be reused across problems, just like cells.
"""
from census import (Index,Path,transform,sha,raw,json,require,Decoder,read,restore,np,cpu,boot,resource,
     gen,Counter,defaultdict,combine,digest,code as dependencies,argparse,need)
from language import normalize
from functools import lru_cache
import io,os


def code():return sha(Path(__file__).read_bytes()+dependencies().encode())


def strata(book,dec):
    known={}
    for fold,group in book['parts'].items():
        for row in group:
            require(row['tag'] not in known,'operator overlap')
            known[row['tag']]=fold
    excluded=set()
    for split in ('selection','transfer'):
        excluded.update(dec.target(restore(r)) for r in book['parts'][split])
    heldout={dec.target(restore(r)) for r in book['parts']['train'] if r['family']=='pass'}
    goals={}
    counts=Counter()
    for row in book['parts']['train']:
        m=dec.target(restore(row))
        require(m and m&need(dec.rules)==need(dec.rules),'missing training instructions')
        if m in excluded:
            counts.update(restricted=1)
            continue
        if m in goals:
            counts.update(duplicate=1)
            continue
        goals[m]=int(m in heldout)
        counts.update(internal=int(m in heldout),fit=int(m not in heldout))
    require(not set(goals)&excluded and set(goals.values())=={0,1},'split')
    return goals,dict(counts)


class Library:
    def __init__(self,index):
        self.ref=index
        self.masks=np.array(sorted(index.books,key=lambda m:(index.cost[m],m)),np.uint32)
        self.price=index.cost[self.masks]
        self.best=index.labels()

    @lru_cache(16384)
    def executable(self,m):
        return transform(*self.ref.books[int(m)])

    def offers(self,m,k):
        rows=np.flatnonzero(self.masks&m==m)[:k]
        require(len(rows) and self.price[rows[0]]==self.best[m],'missing teacher')
        return [(self.executable(self.masks[i]),int(self.price[i])) for i in rows]


def materialize(rules,programs):
    z=list(programs)
    t=cpu()
    paths=[normalize(k) for k in z]
    x=np.full((len(paths),max(map(len,paths))+1),gen.END,np.uint8)
    for i,r in enumerate(paths):x[i,:len(r)]=list(r)
    normalized=[gen.pack(gen.decode(r)) for r in paths]
    ev=rules.evaluate(normalized)
    meta=ev.meta
    mask=ev.masks[:,0].astype(np.uint32)
    active=x!=gen.END
    state=np.zeros((*x.shape,gen.META),np.uint8)
    # Store only active token rows of the proof masks.
    offsets=np.r_[0,np.cumsum(active.sum(1))]
    hits=np.zeros((int(offsets[-1])+1,gen.NT),np.uint32)
    for i in range(0,len(paths),128):
        j=min(i+128,len(paths))
        h,v=gen.frontier(rules.modes,np.ascontiguousarray(x[i:j]),True)
        rows,cols=np.nonzero(active[i:j])
        req=mask[i:j]
        require(((v[rows,cols,x[rows+i,cols]]&req[rows])==req[rows]).all(),'infeasible prefix')
        require((v[np.arange(j-i),active[i:j].sum(1),gen.END]==req).all(),'wrong terminal')
        state[i:j][rows,cols]=h[rows,cols]
        hits[offsets[i]:offsets[j]]=v[rows,cols].astype(np.uint32)
        if i%1024==0:print('proof',i,j,len(paths),round(cpu()-t,4),flush=True)
    return dict(x=x,state=state,mask=mask,info=meta,hits=hits,offsets=offsets)


def save(path,cfg,arrays):
    tmp=path.with_suffix('.writing')
    with tmp.open('wb') as f:
        np.savez_compressed(f,config=np.frombuffer(raw(cfg),np.uint8),**arrays)
    os.replace(tmp,path)
    return digest(path)


def load(path):
    with np.load(path,allow_pickle=False) as f:
        cfg=json.loads(f['config'].tobytes())
        require(cfg['engine']==code(),'changed corpus builder')
        data={k:f[k] for k in f.files if k!='config'}
    return data,cfg


def make(a):
    t=cpu()
    boot()
    dec=Decoder(a.net)
    rules=dec.rules
    book=read(a.book)
    goals,counts=strata(book,dec)
    print('targets',counts,round(cpu()-t,5),flush=True)
    cls=Library(combine(rules,a.rival))
    old=Library(combine(rules,[a.signed]))
    programs={}
    pairs=[]
    seen=set()
    for m,fold in goals.items():
        for arm,idx in enumerate((old,cls)):
            for i,(k,price) in enumerate(idx.offers(m,a.count)):
                ident=programs.setdefault(k,len(programs))
                require((m,arm,ident) not in seen,'duplicate assignment')
                seen.add((m,arm,ident))
                pairs.append((m,fold,arm,i,ident,price))
    print('experiences',len(pairs),len(programs),round(cpu()-t,4),flush=True)
    src=rules.evaluate(list(programs))
    prices=gen.fee(src.meta)
    require(all(int(prices[idx])==price and int(src.masks[idx,0])&m==m
          for m,_,_,_,idx,price in pairs),'label mismatch')
    tensors=materialize(rules,programs)
    require((tensors['mask']==src.masks[:,0]).all() and
            (gen.fee(tensors['info'])==prices).all(),'canonicalization altered label')
    tensors['requests']=np.array(pairs,dtype=np.int32)
    cfg=dict(engine=code(),teacher=list(map(digest,a.rival)),signed=digest(a.signed),
        parent=dec.digest,book=sha(raw(book)),tokens=gen.alphabet(),modes=rules.modes,
        requests=len(goals),split=counts,programs=len(programs),count=a.count,
        semantics=sha(raw([k.hex() for k in programs])))
    h=save(a.out,cfg,tensors)
    del tensors
    data,other=load(a.out)
    require(raw(other)==raw(cfg) and len(data['x'])==len(programs),'reload')
    print('corpus',h,a.out.stat().st_size,len(goals),len(programs),len(pairs),
          round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('net','book','out','signed'):p.add_argument(k,type=Path)
    p.add_argument('rival',type=Path,nargs='+')
    p.add_argument('--count',type=int,default=5)
    make(p.parse_args())
