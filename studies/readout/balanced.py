"""Learn the consequences of a decoder and instruction without collapsing
different carry representations onto their cheapest local fee.

Normalize the synthetic losses within each carry law. Learn comparisons
between laws exclusively from implementations of the same original.
Unobserved physical outcomes contribute no supervised cost or ranking.
"""
import fit_architect as base
from fit_architect import (torch,nn,np,F,raw,sha,Path,args,require,Counter,argparse,divergence)
from architect import predict
from unittest.mock import patch


prior=base.code
pack=base.labels


def code():return sha(Path(__file__).read_bytes()+prior().encode())


def labels(designs,indices):
    (charge,where,targets),obs=pack(designs,indices)
    pos=[]
    play=[]
    reference=[]
    j=0
    for q,idx in zip(designs,indices,strict=True):
        for k in np.unique(q.enc):
            # Every algebra's direct minimum is reserved among its
            # counterfactual starts. Verify this on the sampled panel.
            parent=q.enc[idx]==k
            steps=q.enc[q.alternate]==k
            best=q.root[q.enc==k].min()
            require(parent.any() and steps.any() and q.root[idx][parent].min()==best,'missing minimum')
            pos.append(torch.from_numpy(np.flatnonzero(parent)+j))
            reference.append(float(best))
        j+=len(idx)
    begin=0
    for q in designs:
        for k in np.unique(q.enc):
            play.append(torch.from_numpy(np.flatnonzero(q.enc[q.alternate]==k)+begin))
        begin+=len(q.alternate)
    strata=[]
    begin=0
    for q in designs:
        n=len(q.outcomes)
        if n:strata.append(slice(begin,begin+n))
        begin+=n
    return (charge,where,targets,pos,play,reference),(obs,strata)


def huber(x,y):return F.smooth_l1_loss(x,y,beta=.23)


def physical(area,slack,mapped,a,rng):
    values,groups=mapped
    if not values or not a.hardware:return area.new_zeros(())
    v=torch.tensor(values,dtype=torch.float32)
    i,j=v[:,:2].long().T
    bill=v[:,2:].clone()
    if a.shuffled:
        for k in groups:bill[k]=bill[k][rng.permutation(len(bill[k]))]
    cell=area[i,j]
    time=slack[i,j]
    def joint(x,y):return x+.8*F.relu(.06-y)
    z=joint(cell,time)
    goal=joint(*bill.T)
    # Pairwise gaps are independent of the static normalization.
    loss=[]
    for k in groups:
        d=z[k]
        target=goal[k]
        pair=huber(d[:,None]-d[None,:],target[:,None]-target[None,:])
        order=divergence(target,-3.5*d,.28)
        loss.append(pair+.35*order)
    return huber(cell,bill[:,0])+huber(time,bill[:,1])+.8*torch.stack(loss).mean()


def loss(root,output,truth,mapped,sizes,a,rng):
    fee,discount,confidence=root.unbind(1)
    charge,where,targets,pos,play,reference=truth
    ok,cost,score,area,slack=output.unbind(1)
    if a.randomized:
        order=torch.tensor([0,*list(1+rng.permutation(len(score[0])-1))])
        targets=targets[:,order]
    parts=[]
    delta=torch.empty_like(charge)
    for idx,minimum in zip(pos,reference,strict=True):
        delta[idx]=(charge[idx]-minimum)/6.
        parts.append(divergence(charge[idx],confidence[idx],a.temp))
    plain=huber(fee,delta)+.38*torch.stack(parts).mean()
    if not a.future:return plain
    y=targets>=0
    difference=(targets-targets[:,:1])/6
    opportunities=targets.masked_fill(~y,1.e4)
    delayed=opportunities.min(1).values-targets[:,0]
    value=huber(cost[y],difference[y])+huber(discount[where],delayed/6)
    value=value+.55*F.binary_cross_entropy_with_logits(ok,y.float())
    value=value+.46*divergence(opportunities,score,a.temp).mean()
    # A normalized trajectory competes against stopping, including
    # trajectories that pass through a more expensive intermediate.
    # Use a structural auxiliary head without penalizing a cheaper
    # hardware realization that takes more local gates.
    predicted=predict(root[where],torch.stack([ok,cost,score,area.detach()*0,slack.detach()*0],1),a)
    grouped=[]
    for idx in play:
        target=opportunities[idx].flatten()
        trajectory=-3.5*predicted[idx].flatten()
        grouped.append(divergence(target,trajectory,a.temp))
    future=value+.36*torch.stack(grouped).mean()
    return plain+a.future*future+a.hardware*physical(area,slack,mapped,a,rng)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',default='joint')
    for k in ('shuffled','randomized'):p.add_argument('--'+k,action='store_true')
    for k,v in dict(seed=3111,width=64,hidden=32,epochs=22,menu=44,batch=8,lr=.0022,
                  until=0,failure=1.7,future=1.,hardware=1.15,temp=1.5).items():
        p.add_argument('--'+k,type=type(v),default=v)
    with patch.object(base,'code',code),patch.object(base,'labels',labels),patch.object(base,'loss',loss):
        base.run(args(p))
