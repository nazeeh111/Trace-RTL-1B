"""Complete cost vectors for supervised counterfactual learning.

Freeze a context program. Each instruction gets the area of the whole
circuit after replacing only its owner's instruction. Subtract the minimum
at the same owner. Dormant definitions have zero regret. The label does
not predict the area of a simultaneous rewrite. No sampled reward.
"""
from fit import torch, np, Path, HERE, digest, check
from generative import decode_scores, recover
from demand import normalize
from compare import corpus
import learn
import argparse
import json


def labels(s,plan):
    actual,_,delta,refs=s.update(plan)
    used=(refs[0::2]+refs[1::2])>0
    # Dormant materialization costs are useful as features but swapping
    # an unused definition cannot by itself change the circuit.
    change=np.where(used[s.owner],delta,0)
    best=np.minimum.reduceat(change,s.offset[1:-1])
    regret=change-best[s.owner-1]
    return actual,change,regret


def conditional(z,schedules,temp,context):
    """Average exact conditional regret normalized by circuit price."""
    values=z.detach().numpy().astype('d')
    pos=0
    labels_all=[]
    nodes=[]
    n=0
    for s,reference in schedules:
        end=pos+s.a.count
        greedy=decode_scores(s,values[pos:end])
        if context=='mode':plans=[greedy]
        elif context=='teacher':plans=[s.goal]
        elif context=='both':plans=[greedy,s.goal]
        elif context=='trajectory':plans=[greedy,s.descend(greedy)[1],s.goal]
        else:raise ValueError('unknown context')
        costs=sum(labels(s,plan)[2] for plan in plans)
        labels_all.append(costs/(max(1,reference)*len(plans)))
        nodes.append(s.owner+n)
        n+=s.a.n
        pos=end
    check(pos==len(z) and temp>0,'batch layout')
    group=torch.from_numpy(np.concatenate(nodes)).long()
    y=z/temp
    reference=z.new_full((n,),-torch.inf)
    reference.scatter_reduce_(0,group,y.detach(),'amax')
    numerator=(y-reference[group]).exp()
    denom=z.new_zeros(n).index_add_(0,group,numerator)
    probabilities=numerator/denom[group]
    targets=torch.from_numpy(np.concatenate(labels_all)).to(z.dtype)
    # The existing trainer uses (score - 1). Neutralize that constant.
    return 1.+torch.dot(probabilities,targets)/len(schedules)


def test(path,limit):
    torch.set_num_threads(1)
    rng=np.random.default_rng(717)
    rows=corpus(path,'fit')[0][:limit]
    count=unused=0
    batch=[]
    for _,_,blob in rows:
        s=recover(blob)
        for plan in (s.seed,s.greedy,s.goal):
            v,change,regret=labels(s,plan)
            check(np.all(regret>=0),'negative regret')
            for k in rng.choice(len(change),size=min(32,len(change)),replace=False):
                probe=plan.copy()
                i=s.owner[k]
                probe[i]=k-s.offset[i]
                actual,_,_,refs=s.update(probe)
                check(actual==v+change[k],'incorrect conditional target')
                unused+=int(sum(refs[2*i:2*i+2])==0)
                count+=1
        if len(batch)<3:batch.append((s,max(1,v)))
    total=sum(s.a.count for s,_ in batch)
    x=torch.tensor(rng.normal(size=total),requires_grad=True)
    obj=conditional(x,batch,.7,'teacher')
    obj.backward()
    v=torch.tensor(rng.normal(size=total))
    eps=1.e-5
    est=(conditional(x+eps*v,batch,.7,'teacher')-conditional(x-eps*v,batch,.7,'teacher'))/(2*eps)
    check(abs(x.grad.dot(v).item()-est.item())<1.e-6,'gradient')
    print(json.dumps(dict(circuits=len(rows),probes=count,unused=unused,finite_difference=True)))


def run(a):
    if a.test:
        test(a.data,a.test)
        return
    check(a.out is not None,'supply an output')
    original=learn.identity
    learn.identity=lambda:dict(original(),**{'regret.py':digest(HERE/'regret.py')})
    learn.price=lambda z,items,temp:conditional(z,items,temp,a.context)
    learn.run(a)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',nargs='?',type=Path)
    p.add_argument('--model',choices=('graph','no-cost','independent'),default='graph')
    p.add_argument('--objective',choices=('mixed',),default='mixed')
    p.add_argument('--context',choices=('mode','teacher','both','trajectory'),default='both')
    for name,value in dict(seed=643,width=32,steps=3,epochs=12,batch=12000,pause=-1,stop=1200,
                           ratio=3.,temp=.8,alpha=4.,lr=.0025,test=0).items():
        p.add_argument('--'+name,type=type(value),default=value)
    p.add_argument('--static',action='store_true')
    run(p.parse_args())
