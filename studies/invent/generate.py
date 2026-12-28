"""Emit state polarity and operand addresses for a fresh function.

For a fixed phase, decode the learned program in descending likelihood.
Try operand assignments until one can carry every requested response.
No structural score or mapper call feeds back into the generated choice.
"""
from gauge import (torch,np,raw,sha,restore,FANINS,Generator,Path,inputs,
            WIRES,ORDERS,invert,require,digits,json,code as policy)
from capability import chart,demands,validate
from teach import (assign,library,slice_cost,Mode,programs,restore as original,
             load,score,cpu,time,Counter,argparse,disjoint,random,phase_options)
from functools import lru_cache


def code():return sha(Path(__file__).read_bytes()+policy().encode())


def modes_of(reference,word):
    return tuple(Mode(r.shift,r.reverse,invert(r.rule) if word>>j&1 else r.rule,r.gate)
                 for j,r in enumerate(reference))


def group(values):
    active={}
    for i,t in enumerate(values):
        if t.transition:active[t]=active.get(t,0)|(1<<i)
    return list(active.values())


def solve_fields(h,j,items,cut=10):
    n=len(h)
    if not items:return [0]
    basis=np.array([digits(v,n) for v in items],dtype=np.float64)
    free=basis.sum(0)
    frozen=free-1.
    # Aggregate identical modes before solving for joint orientations.
    J=basis@j@basis.T
    u=basis@(h+j@frozen)
    m=len(items)
    if m<=cut:
        rawbits=((np.arange(1<<m)[:,None]>>np.arange(m))&1)
        q=2.*rawbits-1.
    else:
        rng=np.random.default_rng(371)
        q=1.-2.*rng.integers(0,2,size=(32,m))
        q[0]=1.
        q[1]=-1.
        q[2]=np.where(u>=0,-1.,1.)
        np.fill_diagonal(J,0)
        for _ in range(3*m):
            delta=-q*(q@J+u)
            ix=delta.argmin(1)
            rows=np.where(delta.min(1)<-1.e-8)[0]
            if not len(rows):break
            q[rows,ix[rows]]*=-1.
        rawbits=(q>0)
    price=np.sum(q*(u+.5*(q@J)),1)
    seq=np.argsort(price,kind='stable')
    return list(dict.fromkeys(sum(mask for i,mask in enumerate(items) if rawbits[r,i]) for r in seq))


@torch.no_grad()
def predict(net,reference,width,phases=None,amount=1):
    xs=[z.rule for z in reference]
    x=torch.from_numpy(inputs(xs,width))[None]
    h=net.encode(x)
    if phases is None:
        _,d,j=net.coupling(h)
        phases=solve_fields(d[0].numpy(),j[0].numpy(),group(xs))[:amount]
    signs=torch.tensor([[digits(k,len(xs)) for k in phases]])
    w,r,_=net.produce(h,signs)
    return [(b,np.argsort(-p,kind='stable').tolist(),np.argsort(-o,kind='stable').tolist())
            for b,p,o in zip(phases,w[0].numpy(),r[0].numpy(),strict=True)]


def decode(modes,lib,wires,orders):
    """Construct using the predicted filter order and exact legality mask."""
    row,roles=demands(modes)
    if wires[0]==len(WIRES):
        expr=disjoint(modes,lib)
        validate(modes,expr)
        return expr,dict(wire=len(WIRES),order=0,attempts=1)
    for j,choice in enumerate(wires,1):
        if choice==len(WIRES):
            expr=disjoint(modes,lib)
            validate(modes,expr)
            return expr,dict(wire=choice,order=0,attempts=j)
        try:q=next(chart(row,lib,subsets=[choice],orderings=orders[:1],test=True))
        except ValueError as e:
            if str(e)=='program generation 0':continue
            raise
        expr=q.evaluate(roles,lib)
        validate(modes,expr)
        return expr,dict(wire=q.wire,order=q.order,masks=q.masks,assigned=q.assigned,roles=roles,attempts=j)
    raise ValueError('no valid predicted circuit')


def propose(reference,width,net,lib,force=None):
    start=cpu()
    b,w,z=predict(net,reference,width,phases=[force] if force is not None else None)[0]
    t=cpu()
    modes=modes_of(reference,b)
    x,q=decode(modes,lib,w,z)
    q.update(bits=b,expr=x,inference=t-start,cpu=cpu()-start)
    return modes,x,q


def test(args):
    torch.set_num_threads(1)
    lib=library()
    data=load(args.book)
    net,h=restore(args.net)
    stats=Counter()
    for i,row in enumerate(data['parts']['selection'][:args.size]):
        xs=original(row)
        width=row['width']
        ref=assign(xs,0)
        a,x,q=propose(ref,width,net,lib)
        # Equivariance test under relabeling half the active binary states.
        rng=random.Random(i)
        mask=sum(v for v in group(xs) if rng.randrange(2))
        changed=modes_of(ref,mask)
        z=torch.from_numpy(inputs(xs,width))[None]
        s=phase_options(xs,8,rng)
        bits=torch.tensor([[digits(v,len(ref)) for v in s]])
        x2=torch.from_numpy(inputs([v.rule for v in changed],width))[None]
        swapped=torch.tensor([[digits(v^mask,len(ref)) for v in s]])
        with torch.no_grad():
            score1=net(z,bits)
            score2=net(x2,swapped)
        tol=2.e-4 if h['precision']=='float32' else .25
        require(all(torch.allclose(r,v,atol=tol,rtol=1.e-4) for r,v in
                   zip(score1,score2,strict=True)),'ordering changed prices')
        old=disjoint(ref,lib)
        y,b=[score(slice_cost(width,m,signals)) for m,signals in ((a,x),(ref,old))]
        stats.update(n=1,win=int(y<b),loss=int(y>b),cpu=q['cpu'],requests=q['attempts'],
                    disjoint=int(q['wire']==len(WIRES)),cost=y,baseline=b,gain=100*(1.-y/b))
        if i in [0,11,47,127,191] or i+1==args.size:print(i,dict(stats),flush=True)
    print('passed',dict(stats))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('net',type=Path)
    p.add_argument('--size',type=int,default=64)
    test(p.parse_args())
