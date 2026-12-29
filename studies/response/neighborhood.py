"""Compute a positive semidefinite kernel over unimplemented circuits.

An internal function may survive a rewrite even if its gate tree does
not. We distinguish exact structural overlap, simulated functional
overlap up to complement, and the functions driving at least four loads.
Simulation is only a predictive feature. It cannot discharge a proof.
"""
import sys,random
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'arrival'))
from exposure import (sha,raw,cpu,resource,torch,nn,F,read,store,replace,Quantized,
      quantized,monotonic,np,json,zlib,Counter,math,defaultdict,load,summarize,
      readonly,require,fold,source,argparse,code as inputs,tensors,dataset,HEAD)
from timing_net import decode,sqlite3,dataclass


def code():return sha(Path(__file__).read_bytes()+inputs().encode())


def signatures(graphs):
    """The same primary input has the same pattern over the entire pool."""
    m=graphs[0].n
    require(0<m<=1024,'circuit width')
    rng=random.Random(6029175)
    full=(1<<512)-1
    stimuli=[0]+[rng.getrandbits(512) for _ in range(m)]
    lookup={}
    for g in graphs:
        require(g.n==m,'unmatched inputs')
        fan=[0]*len(g.gates)
        for a,b in g.gates[m+1:]:
            fan[a>>1]+=1
            fan[b>>1]+=1
        for end in g.out:fan[end>>1]+=1
        values=stimuli.copy()
        structure=list(range(0,2*m+1,2))
        match=set()
        drivers=set()
        syntax=set()
        for j,(a,b) in enumerate(g.gates[m+1:],m+1):
            x=structure[a>>1]^(a&1)
            y=structure[b>>1]^(b&1)
            ref=lookup.setdefault((x,y) if x<y else (y,x),len(lookup)+m+1)
            structure.append(2*ref)
            syntax.add(ref)
            t=(values[a>>1]^(full if a&1 else 0))&(values[b>>1]^(full if b&1 else 0))
            values.append(t)
            h=t^full if t&1 else t
            if h:
                match.add(h)
                if fan[j]>=4:drivers.add(h)
        yield syntax,match,drivers


def gram(items):
    """Cosines of binary incidence vectors. Missing sets have private ids."""
    n=len(items)
    y=np.eye(n,dtype=np.float32)
    for i,t in enumerate(items):
        for j in range(i):
            q=items[j]
            y[i,j]=y[j,i]=len(t&q)/math.sqrt(max(1,len(t)*len(q)))
    return y


def compare(graphs):
    rows=list(signatures(graphs))
    return np.stack([gram(v) for v in zip(*rows,strict=True)])


@dataclass
class Example:
    hashes:list
    instruments:torch.Tensor
    costs:torch.Tensor
    vectors:tuple
    affinity:torch.Tensor
    extra:torch.Tensor


def assemble(cache,labels,limit=100000):
    cfg,groups=dataset(cache,labels,limit)
    owner={r.graph:(p,t) for (p,t),vals in groups.items() for r in vals}
    stores=defaultdict(dict)
    for path in labels:
        db=readonly(path)
        for i,p,t,h,g in db.execute('select * from circuits'):
            if h not in owner:continue
            require(p==owner[h][0] and t==fold(p),'graph ownership')
            stores[owner[h]][h]=g
        db.close()
    book={}
    seal=[]
    for parent,parts in groups.items():
        pool=stores.pop(parent)
        ids=[z.graph for z in parts]
        require(len(pool)==len(parts) and set(ids)==pool.keys(),'unpriced construction')
        y=np.stack([r.target for r in parts])
        mask=y[:,:,0]>0
        k=compare([decode(pool[h],h) for h in ids])
        seal.append([parent,sha(k.astype('<f4').tobytes())])
        book[parent]=Example(ids,torch.from_numpy(mask),torch.from_numpy(y),
            tensors([r.data for r in parts]),torch.from_numpy(k),
            torch.from_numpy(np.stack([r.extra for r in parts])))
    require(not stores and len(book)==len(groups),'incomplete kernel')
    return dict(code=code(),signature=sha(raw(seal)),drivers=cfg),book


def check(a):
    t=cpu()
    start=monotonic()
    cfg,rows=assemble(a.cache,a.labels)
    print('loaded',cfg['signature'],cfg['drivers']['counts'],round(cpu()-t,3),flush=True)
    z=Counter()
    bound=1.
    values=[]
    for p,q in rows.items():
        k=q.affinity.numpy()
        require(np.array_equal(k,k.transpose(0,2,1)),'directed kernel')
        bound=min(bound,float(np.linalg.eigvalsh(k.astype(np.float64)).min()))
        if len(q.hashes)>1:
            x,y=np.triu_indices(len(q.hashes),1)
            values.append(k[:,x,y])
        z.update(graphs=len(q.hashes),parents=1,pairs=(len(q.hashes)-1)*len(q.hashes)//2)
    require(bound>-.00001,'negative spectrum')
    u=np.concatenate(values,1)
    print(dict(z),bound,np.round(u.mean(1),4).tolist(),round(cpu()-t,3),
           round(monotonic()-start,2),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('labels',nargs='+',type=Path)
    check(p.parse_args())
