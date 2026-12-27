"""Evaluate a proposed operation by the frontier it *would* leave.

The original miter domain remains intact. No witness, measured cost or
expert training label is passed to the encoder. A small auxiliary network
estimates residual difficulty in each hypothetical state. Search still
commits to exactly one of the branches in greedy mode.
"""
from rebranch import (Path,torch,np,check,sha,Counter,defaultdict,CANDIDATES,
                      interventions,lookup,commit,close,code as rollout_code)
from live import Problem,observe,WIDTH,AUX,LIMIT
from retirement import tensor

# Three gate priors, four retention properties, candidate cofactors,
# the full child distance distribution and continuation statistics.
SCORES=18
RAW=WIDTH+2*AUX
PRE=SCORES+RAW
CHILD=37
D=PRE+CHILD


def code():
    return sha(Path(__file__).read_bytes()+rollout_code().encode())


def relative(values):
    best=values.max(axis=1,keepdims=True)
    return np.clip(values-best,-20,0)


def features(prior):
    """Scalar comparisons across alternatives in the same state."""
    logits=torch.from_numpy(prior[:,:,:3].copy()).log_softmax(1)
    margin=relative(logits.numpy())
    probs=logits.exp().numpy()
    keep=prior[:,:,4:].clip(-20,0)
    extras=np.array([0,1,1,2],np.float32)
    gates=np.concatenate([logits.numpy().clip(-20,0),margin,probs],2)
    results=[]
    for h in range(4):
        k=keep[:,:,h]
        # Joint margins are invariant to per-query additive shifts.
        z=logits.numpy()+k[:,:,None]
        allscores=logits.numpy()[:,:,:,None]+keep[:,:,None,:]
        gap=z-allscores.max(axis=(1,3))[:,None,:]
        outcomes=np.stack([k,np.exp(k),np.full_like(k,extras[h]),k-keep.max(2),
                           logits[:,:,2].numpy()-logits[:,:,1].numpy(),
                           logits[:,:,2].numpy()-logits[:,:,0].numpy()],axis=2)
        results.append(np.concatenate([gates,gap.clip(-20,0),outcomes],axis=2))
    return np.stack(results,axis=2)


@torch.inference_mode()
def evaluate(net,batch):
    """Residual cost features under the frozen compact policy."""
    n=len(batch[0][0])
    x,r=tensor(batch)
    z,h,d=net(n,x,r)
    logp=z.log_softmax(1)
    logh=h.masked_fill(r[:,:,:,0]==0,-1.e4).log_softmax(2)
    dist=d.softmax(1)
    length=torch.arange(13,dtype=torch.float32)
    q=logp.exp()
    joint=(logp[:,:,None]+logh).exp()
    rank=torch.topk(q,3,dim=1).values
    mix=(joint*r[:,:,:,11]).sum((1,2))
    gate_mask=r[:,:,0,0]
    choose=torch.arange(q.size(1))%5==4
    xor=q[:,choose].sum(1)
    maxima=joint.flatten(1).amax(1)
    usage=joint.sum(1)
    counts=r[:,:,:,0].mean(1)
    pmax=(dist*length).sum(1)
    # The newest wire has the final index. Estimate preference to use
    # it again immediately, including whether it would be retained.
    incident=torch.tensor([int(j==n-1) for _,j,_ in lookup(n)[1]],dtype=torch.float32)
    active=(q*incident).sum(1)
    recycle=(joint[:,:,2:].sum(2)*incident).sum(1)
    summary=torch.stack([pmax,(dist*(length-pmax[:,None]).square()).sum(1),
              -(q*logp).sum(1),-(joint*logh).sum((1,2)),mix,xor,maxima,
              (gate_mask*q).sum(1),counts[:,0],counts[:,1]+counts[:,2],
              usage[:,0],usage[:,1]+usage[:,2],usage[:,3],active,recycle,
              r[:,:,0,1].amin(1),r[:,:,0,1].mean(1),r[:,:,0,1].amax(1)],1)
    return torch.cat([dist,summary,rank],1).numpy()


def construct(batch,prior,net,look=True):
    """Gather and batch all children by arity for a single model pass."""
    n=len(batch[0][0])
    b=len(batch)
    check(2<=n<=LIMIT and b<=512 and prior.shape==(b,n*(n-1)*5//2,8),'features')
    out=np.zeros((b,CANDIDATES,D),np.float32)
    codes=np.full((b,CANDIDATES),-1,np.int32)
    x,r=observe(batch)
    scalar=features(prior)
    pending=defaultdict(list)
    for j,(vals,request) in enumerate(batch):
        p=Problem(tuple(vals),request.allowed,request.mask)
        for q,idx in enumerate(interventions(p,prior[j],r[j,:,:,0])):
            action,h=divmod(idx,4)
            if n-1+h.bit_count()>LIMIT:continue
            check(r[j,action,h,0]==1,'incompatible intervention')
            codes[j,q]=idx
            row=out[j,q]
            row[:SCORES]=scalar[j,action,h]
            row[SCORES:PRE]=np.concatenate([x[j,action],r[j,action,0],r[j,action,h]])
            if not look:continue
            s=commit(p,idx)
            done=close(s.values,p) is not None
            wid=len(s.values)
            row[PRE:PRE+3]=[wid,done,wid-n]
            if done:row[PRE+3]=1
            elif wid>=2:pending[wid].append((j,q,s.values,request))
    for wid,group in sorted(pending.items()):
        for lo in range(0,len(group),192):
            block=group[lo:lo+192]
            y=evaluate(net,[(vals,p) for j,q,vals,p in block])
            for i,(j,q,_,_) in enumerate(block):out[j,q,PRE+3:]=y[i]
    check(np.isfinite(out).all() and np.abs(out).max()<65504,'bad feature')
    return out.astype('<f2'),codes

