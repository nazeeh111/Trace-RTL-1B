"""Transfer a pretrained binary solver to coupled two-port residuals.

Every action is annotated with (i) three frozen gate distributions,
(ii) exact support compatibility counts, and (iii) geometry of the
partial specifications. No downstream cell labels enter this encoder.
"""
from network_joint import measure,features,forms,torch,load_model
from shrink import compatible
from specification import ROOT,corr
from pathlib import Path
import numpy as np
import hashlib

def version():
    here=Path(__file__)
    return hashlib.sha256(b''.join(p.read_bytes() for p in [here,here.with_name('network_joint.py'),
            here.with_name('contract.cpp'),ROOT/'recover/sample.cpp',ROOT/'recover/network.py'])).hexdigest()

def profile(problems):
    # A circuit is represented by the distribution of its local tasks.
    # Use one token per statistic. No parent name, program cost, witness,
    # or other proposed implementation is supplied to the generator.
    if not problems:raise ValueError('no tasks')
    batch=[]
    for p in problems:
        m=p.mask.bit_count()
        a,b,c,d=p.allowed
        hard=[]
        soft=0.
        for y,care,_,flex in forms(p.allowed):
            total=care.bit_count();one=y.bit_count()
            hard.append([total/m,min(one,total-one)/m])
            soft+=flex.bit_count()/(3*m)
        lo,hi=sorted(hard[:2])
        same=sorted(x.bit_count()/m for x in p.allowed)
        coupling=corr(p.allowed).bit_count()/m
        n=len(p.inputs)
        batch.append([n/8,n<=4,n>=7,p.exact(),coupling>0,coupling,(a&b&c&d).bit_count()/m,soft,
                      *lo,*hi,*hard[2],*same])
    v=np.asarray(batch,np.float32)
    return np.stack((v.mean(0),v.std(0),v.max(0)))

def address(n):
    i,j=np.triu_indices(n,1)
    return np.repeat((i*n+j)*5,5)+np.tile(np.arange(5),len(i))

def quad(v):
    # v[batch,pair,4,2] partitions forced output observations by both
    # signed operands. Select the truth region of each primitive.
    return np.concatenate([v[:,:,::-1],v[:,:,1:3].sum(2,keepdims=True)],axis=2)

def contingencies(x,y,w,i,j):
    obs=features(x,y,w,8)
    return obs[:,i,j].reshape(len(x),-1,4,2)

def formulas(freq):
    hit=quad(freq)
    total=freq.sum(2,keepdims=True)
    miss=total-hit
    corr=4*(hit[...,1]*miss[...,0]-hit[...,0]*miss[...,1])
    err=hit.min(-1)+miss.min(-1)
    pure=np.minimum(hit.sum(-1),miss.sum(-1))
    ratio=hit.sum(-1)
    yes=(hit[...,0]+miss[...,1])
    bias=1.-2.*yes
    return corr,err,pure,ratio,bias

@torch.no_grad()
def encode(batch,base,flip=True):
    x,r,m=measure(batch)
    b,n,_=x.shape
    if not 2<=n<=20:raise ValueError('network width')
    i,j=np.triu_indices(n,1)
    ix=address(n)
    shape=(b,len(i),5)
    def count(t):return np.bitwise_count(t).sum(-1,dtype=np.float32)
    total=count(m)
    def tile(a):return np.broadcast_to(a[:,None,None],shape)
    all_w=[]
    all_r=[]
    all_b=[]
    all_s=[]
    likelihood=[]
    def predict(ft):
        return base(torch.from_numpy(ft)).log_softmax(1).numpy()[:,ix].reshape(shape)
    for y,w,z,u in forms(r):
        real=count(w)
        fraction=tile(real/total)
        f=features(x,y,w,16)
        prob=predict(f)
        if flip:
            opposite=np.ascontiguousarray(f[..., [1,0,3,2,5,4,7,6,8,9,10,11,12,13,14,15]])
            prob=np.logaddexp(prob,predict(opposite))-np.log(2.)
        use=tile(real>0)
        prob=np.where(use,prob,-1.e4)
        likelihood.append(prob)
        pr=np.exp(prob)
        peak=tile(pr.max((1,2)))
        sharp=tile((pr*prob).sum((1,2))*.25)
        hard=f[:,i,j,:8].reshape(b,len(i),4,2)
        a,e,l,t,s=formulas(hard)
        sc,se,sl,_,_=formulas(contingencies(x,z,u,i,j))
        e=np.where(use,e,0.)
        s=np.where(use,s,0.)
        vec=np.stack([fraction,prob.clip(-15,0)/4,np.sqrt(pr),peak,sharp,abs(a),
                     e,l,t,abs(s),abs(sc),se,sl],-1)
        all_w.append(vec)
        all_r.append(a)
        all_b.append(s)
        all_s.append(sc)
    raw=np.stack(likelihood,0)
    prior=np.logaddexp.reduce(raw,axis=0)
    missing=prior.max((1,2))<-500
    if np.any(missing):prior[missing]=-np.log(len(ix))
    a,bv,ab=all_w
    contract=compatible(batch)[:,ix].reshape(*shape,5)
    both,left,right,cost,sep=contract.transpose(3,0,1,2)
    half=np.minimum(left,right)
    merit=1.9*(both==0)-3*both+(half==0)-2*half+.5*sep-.2*cost
    tail=np.stack([both,np.maximum(left,right),half,both==0,half==0,cost/3,sep,
                   merit*.25,np.prod(all_r,0),np.prod(all_b,0),np.prod(all_s,0),
                   np.broadcast_to((np.arange(5)==4),shape),tile(np.full(len(x),n/8))],-1)
    feat=np.concatenate([(a+bv)*.5,np.abs(a-bv),ab,tail],-1)
    # The residual head starts at the symmetric three-projection policy
    # with the same compatibility bias as the explicit heuristic control.
    logits=(prior+.55*merit)
    logits=logits-logits.max((1,2),keepdims=True)
    return np.concatenate([logits[...,None],feat],axis=-1).reshape(len(x),len(ix),-1).astype(np.float32)

if __name__=='__main__':
    from lesson import snapshot
    from corpus import read
    from collections import defaultdict
    import sys,time
    torch.set_num_threads(1)
    net=load_model(sys.argv[2])
    data=defaultdict(list)
    for tag,seed,kind,fold,text in snapshot(sys.argv[1],16):
        p,_=read(text)
        data[len(p.inputs)].append((p.inputs,p))
    for n,b in sorted(data.items()):
        x=b[:128]
        t=time.process_time()
        v=encode(x,net)
        print(n,len(x),v.shape,float(v.min()),float(v.max()),time.process_time()-t,flush=True)

