"""Learn how to combine circuits using the true reachable cost at each step.

For a pair of parent programs use one real preference per site. Threshold
all preferences by a common uniform variable. The value and an almost-
everywhere derivative of the resulting cost can be evaluated in one pass.
No submodularity or independence of alternative uses is assumed.
"""
from fit import torch, Path, np, digest, HERE, check
from generative import recover, decode_scores
from actions import INV
from pins import checked_corpus
from functools import lru_cache
import ctypes as C
import json
import argparse
import learn


@lru_cache(None)
def native():
    lib=C.CDLL(str(HERE/'_crossover.so'))
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    lib.chain.argtypes=[C.c_int,C.c_int,i,i,C.c_int,C.c_int,i,i,i,i,i]
    lib.chain.restype=C.c_int
    return lib


def chain(s,left,right,order):
    n=s.a.n
    path=np.ascontiguousarray(order,dtype=np.int32)
    check(path.shape==(n-1,) and s.out.ndim==1 and s.offset.shape==(n+1,) and s.ops.shape==(s.a.count,9),
          'program shape')
    totals=np.empty(n,dtype=np.int32)
    result=native().chain(n,s.a.count,s.offset,s.ops,INV,len(s.out),s.out,
                          s.pack(left),s.pack(right),path,totals)
    check(not result,'invalid transition list')
    return totals


def best_path(s,left,right,priority):
    check(priority.shape==left.shape and np.isfinite(priority).all(),'order score')
    order=np.argsort(-priority[1:],kind='stable')+1
    values=chain(s,left,right,order)
    k=int(np.argmin(values))
    subset=order[:k]
    z=left.copy()
    z[subset]=right[subset]
    return int(values[k]),z


def expectation(s,left,right,prob):
    check(prob.shape==left.shape and (prob>=0).all() and (prob<=1).all(),'invalid probability')
    order=np.argsort(-prob[1:],kind='stable')+1
    values=chain(s,left,right,order)
    delta=np.zeros(len(left),np.float64)
    delta[order]=np.diff(values)
    return values[0]+delta.dot(prob),delta


def combine(s,left,right,z):
    p=s.pack(right)
    q=s.pack(left)
    return best_path(s,left,right,z[p]-z[q])


def objective(scores,items,temp,mode):
    # Treat the sampled parent pair as fixed for this local surrogate.
    # Backpropagate through all switch probabilities. The first row of
    # each program is the dummy constant and has zero marginal cost.
    current=0
    losses=[]
    for s,v in items:
        end=current+s.a.count
        z=scores[current:end]
        chosen=decode_scores(s,z.detach().numpy())
        pairs=[(s.context,s.goal)]
        if mode in ('model','both'):
            challenger=(chosen,s.goal)
            pairs=([challenger] if mode=='model' else pairs+[challenger])
        values=[]
        for x,y in pairs:
            delta=z[torch.from_numpy(s.pack(y)).long()]-z[torch.from_numpy(s.pack(x)).long()]
            prob=torch.sigmoid(delta/temp)
            cost,grad=expectation(s,x,y,prob.detach().double().numpy())
            values.append((cost+(prob-prob.detach()).dot(z.new_tensor(grad)))/max(1,v))
        losses.append(torch.stack(values).mean())
        current=end
    check(len(scores)==current,'batch size')
    return torch.stack(losses).mean()


def train(a):
    old=(learn.batches,learn.price,learn.identity,learn.corpus)

    def record(rows,epoch,options):
        for graph,items in old[0](rows,epoch,options):
            offset=0
            q=0
            packed=graph.base.numpy()
            for s,value in items:
                x=packed[q:q+s.a.n]-s.offset[:-1]-offset
                s.context=x.astype(np.int32)
                check(s.update(s.context)[0]==value,'stale context')
                q+=s.a.n
                offset+=s.a.count
            yield graph,items

    try:
        learn.batches=record
        learn.price=lambda z,items,temp:objective(z,items,temp,a.parents)
        learn.corpus=checked_corpus
        learn.identity=lambda:dict(old[2](),**{k:digest(HERE/k) for k in ('crossover.py','crossover.cpp','pins.py')})
        learn.run(a)
    finally:
        learn.batches,learn.price,learn.identity,learn.corpus=old


def test(path):
    from check import net, table
    from generative import inputs, Network
    torch.set_num_threads(1)
    rng=np.random.default_rng(31)
    programs=0
    moves=0
    error=0.
    for i in range(72):
        original=net(i,6+i%8)
        s=inputs(Network(original))
        for trial in range(3):
            a,b=(np.r_[0,rng.integers(np.diff(s.offset)[1:])].astype(np.int32) for _ in range(2))
            p=rng.uniform(.05,.95,size=len(a))
            order=np.argsort(-p[1:],kind='stable')+1
            values=chain(s,a,b,order)
            x=a.copy()
            for step,value in enumerate(values):
                if step:x[order[step-1]]=b[order[step-1]]
                area,_,realized=s.a.walk(x,True)
                check(area==value and table(original)==table(realized),'wrong price or function')
                programs+=1
            best,winner=best_path(s,a,b,p)
            check(min(values)==s.verify(winner)==best,'best')
            cost,gradient=expectation(s,a,b,p)
            probs=-np.diff(np.r_[1.,p[order],0.])
            check(abs(cost-values.dot(probs))<1.e-7,'integral')
            vec=rng.uniform(-1.,1.,size=len(a))
            eps=1.e-7
            measured=(expectation(s,a,b,p+eps*vec)[0]-expectation(s,a,b,p-eps*vec)[0])/(2*eps)
            diff=abs(measured-gradient.dot(vec))
            error=max(error,diff)
            check(diff<1.e-5,'directional derivative')
            moves+=1
    items=[]
    for _,_,blob in checked_corpus(path,'fit')[0][:32]:
        s=recover(blob)
        s.context=s.seed
        items.append((s,s.update(s.seed)[0]))
        priority=rng.random(s.a.n)
        v,trial=best_path(s,s.seed,s.goal,priority)
        check(s.update(trial)[0]==v,'realistic replay')
    size=sum(s.a.count for s,_ in items)
    z=torch.randn(size,dtype=torch.float64,requires_grad=True)
    loss=objective(z,items,.75,'both')
    loss.backward()
    check(torch.isfinite(z.grad).all() and z.grad.abs().sum()>0,'autograd')
    print(json.dumps(dict(programs=programs,derivatives=moves,max_error=error,
                          realistic=len(items),actions=size,autograd=True)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path,nargs='?')
    p.add_argument('--model',choices=('graph','independent','no-cost'),default='graph')
    p.add_argument('--parents',choices=('context','model','both'),default='both')
    for k,v in dict(seed=643,width=32,steps=3,epochs=12,batch=12000,pause=-1,stop=1200,
                    ratio=3.,temp=.55,alpha=12.,lr=.0025).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--static',action='store_true')
    p.add_argument('--test',action='store_true')
    args=p.parse_args()
    if args.test:test(args.data)
    else:
        check(args.out,'missing training directory')
        args.objective='mixed'
        train(args)
