"""An implementation residual inside the sparse gate/retirement decoder.

Observe the intact transformer's signed candidate embeddings and exact
survival mask. Compare only ready actions witnessed in the same state.
The fitting record carries no processor name, circuit HDL or path.
"""
from proposals import (Path,sys,HERE,STUDY,LIVE,BASE,accelerated,server,torch,sha,raw,
     check,json,Problem,Solution,search,np,Counter,defaultdict,step,frontier,zlib,sqlite3,
     resource,argparse,os,time,shutil,SimpleNamespace,Graph,cpu,code as supervision,
     model,freeze,verify_word,solution,read,create,commit,value,task)
from policy import observe,retention,moments
from live import moves
from torch import nn
from torch.nn import functional as F
from functools import lru_cache
from safetensors.torch import save_file,load_file
from safetensors import safe_open
from dataclasses import dataclass
import math


def code():return sha(Path(__file__).read_bytes()+supervision().encode())


@lru_cache(None)
def layout(n):
    # The two orders of a fan-in pair are equivalent if the phase
    # and which operand is retained are swapped as well.
    tags=moves(n)
    ix=torch.tensor(tags)
    return tuple(ix[:,j] for j in range(3))


def side_features(batch):
    n=len(batch[0][0])
    m=len(moves(n))
    left,right,op=layout(n)
    b=len(batch)
    k=torch.arange(4).reshape(1,1,4)
    a=(k&1).float()
    c=(k>>1).float()
    xor=(op==4).float().reshape(1,m,1)
    u=(op&1).float().reshape(1,m,1)
    v=((op>>1)&1).float().reshape(1,m,1)
    flags=[]
    for x,p in batch:
        # Constant on every 4-row block. A structural feature only,
        # never a claim that arbitrary caller rows have ALU semantics.
        blocks=p.mask%15==0 and not (p.mask&(p.mask+1))
        select=p.mask//15*7
        flags.append([int(blocks and not ((z^(z>>1))&select)) for z in x])
    f=torch.tensor(flags,dtype=torch.float32)
    j=f[:,left,None]
    l=f[:,right,None]
    features=(a+c,a*c,xor,u+v,u*v,u*a+v*c,j+l,j*l,j*u+l*v,j*a+l*c)
    return torch.stack([r.expand(b,m,4) for r in features],-1)


@torch.inference_mode()
def inspect(actor,batch,audit=False):
    """Intercept the residual input without changing weights or outputs.

    A routed batch may have interleaved experts. Recreate the row
    permutation and test it against both original heads in the audit.
    """
    m=actor.model
    n=len(batch[0][0])
    x=observe(batch)
    _,r=retention(batch)
    projected=[]
    with m.lock:
        handle=m.net.keep.register_forward_pre_hook(lambda _,args:projected.append(args[0]))
        try:gate,keep,price=m.apply(x,n,r)
        finally:handle.remove()
    if m.mode=='off':states=projected[0]
    else:
        path=m.tree(moments(x))
        if m.mode=='permuted':path=(path+m.tree.k//3)%m.tree.k
        order=np.argsort(path,kind='stable')
        states=torch.cat(projected)[torch.from_numpy(np.argsort(order))]
    legal=r[...,0].bool()
    use=keep.masked_fill(~legal,-1.e4).log_softmax(2)
    joint=gate[:,:,None]+use
    if audit:
        check(torch.allclose(keep,m.net.keep(states).squeeze(-1),atol=2e-5,rtol=2e-5),
            'wrong expert address order')
        z,t,k=actor.score(batch)
        check(np.array_equal(legal.numpy(),k) and np.array_equal(z,gate.numpy()) and
              np.array_equal(t,use.numpy()),'different base policy')
    # Preserve activations of the retirement head before SiLU, followed
    # by exact row counts, polarity data and the old normalized beliefs.
    extra=torch.stack((gate.log_softmax(1)[:,:,None].expand_as(use).clamp_min(-16),
               use.clamp_min(-16),legal.float()),-1)
    side=side_features(batch)
    y=torch.cat((states.float(),r.float(),side,extra),-1)
    check(torch.isfinite(y).all() and torch.isfinite(joint).all() and
          states.shape[-1]==40 and y.shape[-1]==69 and legal.any((1,2)).all(),f'bad features: {y.shape}')
    return y,joint,legal


def distinct(item,r):
    """Assign a solution's measured cost to each of its ready operations.

    Alternatives can rejoin. The optimistic value is the *best witnessed*
    action-specific continuation among the emitted solutions. A more
    expensive witness never demotes an action in a cheaper witness.
    """
    p=task(item['profile'])[1]
    rows={}
    for record in item['kept']:
        w=solution(record['solution'])
        verify_word(p,w,item['profile'][2])
        prices=[value(r,record,q) for q in range(2)]
        check(all(a>=0 and d>=0 for a,d in prices),'unsupported implementation')
        target=[record['charge'],len(w.gates),prices[0][0],prices[1][0],2.-prices[0][1],2.-prices[1][1]]
        for t,state,left,actions in frontier(p,w):
            key=state.inputs
            a=rows.setdefault(key,[state,t,[]])
            a[2].append((actions,target))
    for state,t,alternatives in rows.values():
        # A lone witnessed choice conveys no preference between branches.
        if len({tuple(ids) for ids,y in alternatives})<2:continue
        options=sorted({z for ids,y in alternatives for z in ids})
        if len(options)<2:continue
        labels=np.full((len(options),6),np.inf)
        for ids,y in alternatives:
            for z in ids:
                i=options.index(z)
                labels[i]=np.minimum(labels[i],y)
        if not np.any(labels.max(0)-labels.min(0)>1.e-5):continue
        check(np.isfinite(labels).all(),'missing labels')
        yield state,t,options,labels


def positions(result):
    out=defaultdict(list)
    for j,item in enumerate(result['rows']):
        for state,t,options,costs in distinct(item,result):
            parent=sha(raw(item['profile'][:2]))
            signature=sha(raw([state.inputs,state.allowed]))
            out[len(state.inputs)].append(dict(p=state,options=options,depth=t,targets=costs,
                     parent=parent,full=signature,ordinal=j))
    return out


def pack(result,actor,audit=False):
    """Only store the action embeddings for supported interventions."""
    grouped=positions(result)
    sizes=Counter()
    records=[]
    for n,examples in sorted(grouped.items()):
        for i in range(0,len(examples),96):
            block=examples[i:i+96]
            x=[(t['p'].inputs,t['p']) for t in block]
            with accelerated():data,seeds,masks=inspect(actor,x,audit and i==0)
            for j,row in enumerate(block):
                take=row['options']
                check(masks[j].flatten()[take].all(),'illegal observed edit')
                X=data[j].flatten(0,1)[take]
                y=seeds[j].flatten()[take]
                sizes.update(choices=len(take),states=1,roots=int(row['depth']==0),
                       change=int(np.ptp(row['targets'][:,3])>0))
                info={k:v for k,v in row.items() if k not in ('p','targets')}
                records.append(dict(info,x=X.half().numpy().tobytes().hex(),
                     label=row['targets'].tolist(),base=y.tolist()))
    return dict(rows=records,counts=dict(sizes))


def payload_hash(r):
    return sha(raw([r['i'],r['rows'],r['metrics'],r['stats']]))


def make_data(a):
    freeze()
    t=cpu()
    db=sqlite3.connect(a.ledger.resolve().as_uri()+'?mode=ro',uri=True)
    cfg=json.loads(db.execute('select stamp from settings where i=0').fetchone()[0])
    actor=model(a.parts)
    check(raw(actor.model.metadata)==raw(cfg['model']) and cfg['version']==supervision()
             and cfg['settings']['widths']==[1,4],'different teacher')
    data=dict(source=cfg,version=code())
    out=create(a.out,data)
    counts=Counter()
    print('start',sha(raw(data)),round(cpu()-t,4),flush=True)
    for i in range(a.start,a.stop,a.step):
        row=read(db,i)
        if row is None:
            if a.partial:continue
            raise ValueError('missing trajectory batch '+str(i))
        key=payload_hash(row)
        result=read(out,i)
        if result is None:
            z=cpu()
            result=pack(row,actor,i==a.start or i%128==0)
            result.update(i=i,key=key,cpu=cpu()-z)
            commit(out,i,result)
        check(result['key']==key and result['i']==i,'changed trajectories')
        counts.update(result['counts'])
        counts.update(seconds=result['cpu'])
        print(i,dict(counts),round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('ledger','parts','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,stop=1216,step=8).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--partial',action='store_true')
    make_data(p.parse_args())
