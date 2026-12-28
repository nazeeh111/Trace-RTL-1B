"""Convert factor fields into exact circuit programs.

Two decoders use the same network. One emits the most likely joint
response independently in each mode. The other pins a complete legal
mode at each step to minimize the conditional expectation of the final
shared expression cost. This second bound applies to catalogue price,
not to physical area or the size of the global instruction decoder.
"""
from field import (library,require,sha,raw,Path,torch,np,math,low,Relation,variable,WIRES,
                   weights,expectation,factor,design,domains,free,cpu,code as model)
from basis import assign,restore,STYLES,SHAPES,argparse,load,itertools,random,ALL
from field import Solver,fixed


def code():return sha(Path(__file__).read_bytes()+model().encode())


@torch.no_grad()
def maximize(t,allowed):
    n=t.size(1)
    v=t[:,:,4:].reshape(len(t),n,4,16)
    joint=(t[:,:,:4,None]+v[:,:,0,None,:]).flatten(2)
    score=v[:,:,None,1:,:].masked_fill(allowed[0]==0,-1.e6)
    peak,cols=score.max(-1)
    pick=(peak.sum(-1)+joint).masked_fill(~allowed[1],-1.e8).argmax(-1)
    out=cols.gather(2,pick[...,None,None].expand(-1,-1,1,3)).squeeze(2)
    return torch.cat([pick[...,None],out],-1)


def indices(bitset):
    while bitset:
        k=low(bitset)
        yield k
        bitset^=1<<k


def table(cost):
    return torch.tensor(list(cost),dtype=torch.int32)


def discrete(labels,cost):
    codes=labels.long()&15
    union=(torch.nn.functional.one_hot(codes,16).bool().any(1).long()<<torch.arange(16)).sum(-1)
    return cost[union].sum(-1)


def emit(rel,lib,shape,rows):
    require(len(rows)==rel.n and all(len(v)==4 for v in rows),'response size')
    for i,row in enumerate(rows):
        require(rel.ok[i]>>row[0]&1,'phase')
        for j,f in enumerate(row[1:]):
            require(rel.plane(i,row[0],j,shape[j])>>f&1,'illegal instruction')
    assignments=[rows[i] for i in rel.indices]
    def column(r,args):
        return lib.lower(tuple(row[r]&15 for row in assignments),rel.m,args)
    a,b=variable(0),variable(1)
    h=column(0,(a,b))
    buf=a,b,h
    x=tuple(column(j+1,(buf[l],buf[r])) for j,(l,r) in enumerate(WIRES[k] for k in shape))
    return rel.check(x,[q[0] for q in rows])


def round_down(p,legal,order=None):
    """Choose the least expensive letter under all remaining uncertainty.

    O(n) products of incidence vectors with floating point zero intact.
    No division by an unavailable symbol or a vanishing probability.
    """
    p=p.detach().double()
    p=p/p.sum(-1,keepdim=True)
    n=p.size(1)
    order=list(range(n)) if order is None else list(order)
    require(sorted(order)==list(range(n)),'order')
    x=p[:,order]
    mask,w=weights(torch.float64)
    a=x@mask
    tail=a.flip(1).cumprod(1).flip(1)
    left=torch.ones_like(a[:,0])
    before=float((tail[:,0]*w).sum())
    actions=[None]*n
    path=[before]
    for j,i in enumerate(order):
        right=tail[:,j+1] if j+1<n else 1.
        costs=(left*right*w)@mask.T
        fields=costs[None,1:].expand(64,-1,-1).masked_fill(~legal[i],float('inf'))
        values,tokens=fields.min(-1)
        whole=costs[0].repeat(4)+values.sum(-1)
        chosen=int(whole.argmin())
        after=float(whole[chosen])
        require(math.isfinite(after) and after<=path[-1]+1.e-7,'rounding increased expected cost')
        actions[i]=[chosen,*tokens[chosen].tolist()]
        path.append(after)
        left=left*mask[[k&15 for k in actions[i]]]
    return actions,path


def test(a):
    torch.set_num_threads(1)
    torch.manual_seed(1237)
    lib=library()
    b=load(a.book)
    m=Solver().eval()
    rng=random.Random(130)
    n=0
    costs=table(lib.cost)
    reduced=0
    from basis import equivalence
    for i,row in enumerate(b['parts']['train'][:a.end]):
        values=restore(row)
        r=Relation(values,rng.choice(STYLES))
        shape=rng.choice(SHAPES)
        mask=domains(r,shape)
        allowed=factor(torch.from_numpy(mask.astype(np.int32))[None])
        x=torch.from_numpy(design(values,row['width'],r,shape))[None]
        pool={}
        with torch.no_grad():
            for model_ in (fixed,m):
                logits,p,_,_=model_(x,allowed)
                require(float((p.sum(-1)-1).abs().max())<.0001,'marginal normalization')
                arg=maximize(logits,allowed)[0].tolist()
                bound,path=round_down(p[0],allowed[0][0].bool(),rng.sample(range(r.n),r.n))
                q=discrete(torch.tensor([arg,bound]),costs)
                require(abs(float(q[1])-path[-1])<1.e-6,'certificate')
                reduced+=int(q[1]<q[0])
                for rows in (arg,bound):
                    block=emit(r,lib,shape,rows)
                    g=block.graph(row['width'],'bk')
                    pool[sha(g.binary())]=g
                    n+=1
        equivalence(row,pool)
    print('pass',n,'rounding improvements',reduced,'cpu',cpu())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('book',type=Path)
    p.add_argument('--end',type=int,default=24)
    test(p.parse_args())
