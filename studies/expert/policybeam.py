"""Beam search on last-use programs, preserving the original row domain.

No source instruction or teacher decision is an inference input. Only
the relation, explicit size limit, model scores and verified compatible
support sets are used. A beam of one never reverts a committed gate.
"""
from racer_run import Runtime,restore as cofactor,code as compact_code
from live import (observe,after,finish,code as live_code,sha,Path,Problem,Solution,
                  LIMIT,check,time,json,np,moves,step,supports,Counter,defaultdict)
from retirement import tensor,Model,torch,restore as survivor,code as net_code
from rollout import Analytic,address,oracle,code as parent_code,load as prior
from phase import map_all,replay
from package import sha as file_sha
from dataclasses import dataclass
from functools import lru_cache


def code():
    return sha(Path(__file__).read_bytes()+(live_code()+net_code()+compact_code()+parent_code()).encode())


@dataclass(frozen=True)
class State:
    ids:tuple
    values:tuple
    ops:tuple
    score:float


class Advisor:
    def __init__(self,name,model):
        self.name=name
        self.model=model
        self.stats=Counter()
        self.rng=np.random.default_rng(251)

    @torch.inference_mode()
    def score(self,batch):
        n=len(batch[0][0])
        self.stats.update(frontiers=len(batch),batches=1,wide=(n>8)*len(batch))
        x,r=tensor(batch)
        joint=None
        if self.name in ('gate','joint'):
            z,h,d=self.model(n,x,r)
            if self.name=='joint':
                joint=h.masked_fill(r[:,:,:,0]==0,-1.e4).log_softmax(2).numpy()
            values=z.numpy()
        elif self.name=='ordered':
            values=np.zeros(tuple(x.shape[:2]),np.float32)
        elif self.name=='cofactor' and n<=8:
            values=self.model.run(n,x.numpy())[0]
        else:
            net=self.model
            if self.name=='cofactor':
                net='contract'
                self.stats['analytic']+=len(batch)
            if hasattr(net,'predict'):
                whole=net.predict(batch)
            else:whole=oracle(batch,net,self.rng,.55)[0]
            values=whole[:,address(n)]
        check(np.isfinite(values).all() and (joint is None or np.isfinite(joint).all()),'bad logits')
        return values,joint,r[:,:,:,0].numpy().astype(bool)


def load(name,weight=None):
    if name in ('gate','joint'):
        m,info=survivor(weight)
        return Advisor(name,m),dict(network=file_sha(weight),precision=info['precision'])
    if name=='cofactor':
        return Advisor(name,Runtime(cofactor(weight)[0])),dict(network=file_sha(weight))
    if name=='ordered':
        check(not weight,'unexpected weight')
        return Advisor(name,None),{}
    model,info=prior(name,weight)
    return Advisor(name,model),info


@lru_cache(None)
def lookup(n):
    return np.array([0,1,1,2],np.int32),tuple(moves(n))


def propose(state,p,remaining,score,uses,legal,beam,stats):
    n=len(state.ids)
    extra,actions=lookup(n)
    # Keeping an extra operand consumes one of the remaining uses.
    valid=legal&((extra<=remaining+2-n)&(n-1+extra<=LIMIT))[None,:]
    if uses is not None:
        joint=score[:,None]+uses
    else:
        # Strict consume-first policy, then gate score, then tie order.
        joint=score[:,None]-extra[None,:]*(float(np.ptp(score))+8.)
    indices=np.flatnonzero(valid.reshape(-1))
    stats['candidates']+=len(indices)
    if not len(indices):return
    priorities=joint.reshape(-1)[indices]
    order=np.argsort(-priorities,kind='stable')
    logz=np.logaddexp.reduce(priorities,dtype=np.float64)
    x=state.values
    existing={0,p.mask,*x,*(p.mask^v for v in x)}
    cnt=0
    for idx in order:
        pos,h=divmod(int(indices[idx]),4)
        i,j,k=actions[pos]
        value=step(i,j,k,x,p.mask)
        if value in existing:
            stats['alias']+=1
            continue
        unchanged=after(n,i,j,h)
        ops=state.ops+((state.ids[i],state.ids[j],k),)
        ids=tuple(state.ids[r] for r in unchanged)+(len(p.inputs)+len(state.ops),)
        cols=tuple(x[r] for r in unchanged)+(value,)
        yield State(ids,cols,ops,state.score+float(priorities[idx]-logz))
        cnt+=1
        if cnt>=beam:break


def start(requests,beam,stats):
    grouped=defaultdict(list)
    for i,(p,limit) in enumerate(requests):
        n=len(p.inputs)
        check(2<=n<=LIMIT and p.mask.bit_length()<=256 and 0<=limit<=10,'decoder bounds')
        grouped[n].append(i)
    states=[[] for _ in requests]
    for n,indices in sorted(grouped.items()):
        pairs=[(requests[i][0].inputs,requests[i][0]) for i in indices]
        masks=supports(pairs)
        for i,rows in zip(indices,masks,strict=True):
            p,limit=requests[i]
            stats['supports']+=len(rows)
            for subset in rows[:beam]:
                if len(subset)>limit+2:break
                initial=State(subset,tuple(p.inputs[j] for j in subset),(),0.)
                states[i].append(initial)
    return states


def search(requests,policy,beam=1,extra=0):
    check(1<=len(requests)<=512 and 1<=beam<=24 and 0<=extra<=2,'beam configuration')
    stats=Counter(queries=len(requests))
    states=start(requests,beam,stats)
    solutions=[{} for _ in requests]
    visits=[0]*len(requests)
    for t in range(max(l for p,l in requests)+1):
        buckets=defaultdict(list)
        for i,(current,(p,limit)) in enumerate(zip(states,requests,strict=True)):
            unfinished=[]
            for item in current:
                sol=finish(p,item.ids,item.values,item.ops)
                if sol is not None:
                    check(len(sol.gates)<=limit and (beam!=1 or visits[i]==t),'output budget')
                    solutions[i][sol]=max(solutions[i].get(sol,-float('inf')),item.score)
                else:unfinished.append(item)
            if t>=limit:continue
            if solutions[i] and min(len(z.gates) for z in solutions[i])+extra<=t:continue
            for item in unfinished:
                if len(item.ids)>=2:buckets[len(item.ids)].append((i,p,limit-t,item))
        if not buckets:break
        pending=[{} for _ in requests]
        for n,block in sorted(buckets.items()):
            for off in range(0,len(block),96):
                group=block[off:off+96]
                scores,uses,legal=policy.score([(item.values,p) for i,p,left,item in group])
                for r,(i,p,left,item) in enumerate(group):
                    visits[i]+=1
                    stats['expanded']+=1
                    h=uses[r] if uses is not None else None
                    for new in propose(item,p,left,scores[r],h,legal[r],beam,stats):
                        key=tuple(sorted(new.values))
                        if key not in pending[i] or pending[i][key].score<new.score:pending[i][key]=new
        states=[sorted(v.values(),key=lambda p:-p.score)[:beam] for v in pending]
    results=[]
    for (p,limit),offers in zip(requests,solutions,strict=True):
        pool=sorted(offers,key=lambda sol:(len(sol.gates),-offers[sol]))
        for a in pool:
            check(a.verify(p)==a.prune(len(p.inputs)) and len(a.gates)<=limit,'invalid answer')
        results.append(pool)
        stats.update(solved=int(bool(pool)),plans=len(pool))
    return results,visits,stats


def best(requests,offers):
    flat=[(len(p.inputs),a) for (p,l),answers in zip(requests,offers,strict=True) for a in answers]
    if not flat:return [(None,None)]*len(requests)
    rows=iter(map_all(flat))
    out=[]
    for (p,l),answers in zip(requests,offers,strict=True):
        group=[(replay(p,z,next(rows)),len(z.gates),k,z) for k,z in enumerate(answers)]
        out.append((min(group)[3],min(group)[0]) if group else (None,None))
    return out


def test():
    from twins import example
    from project import contract
    import random
    torch.set_num_threads(1)
    torch.manual_seed(198)
    rng=random.Random(7132)
    batch=[]
    for n in range(2,9):
        for i in range(20):
            p=example(n,1+i%6,i*17+7,bool(i%2))
            more=i%5
            extra=tuple(rng.getrandbits(1<<n) for _ in range(more))
            q=Problem(tuple([*p.inputs,*extra]),p.allowed,p.mask)
            batch.append((q,10))
    free=Problem((0,1),(1,1,1,1),1)
    batch.append((free,1))
    stats=Counter()
    for beam in (1,4):
        for kind in ('ordered','gate','joint','contract'):
            net=Advisor(kind,Model().eval()) if kind in ('gate','joint') else load(kind)[0]
            seq,v,c=search(batch,net,beam,1)
            check(sum(v)==c['expanded'] and seq[-1] and not seq[-1][0].gates,'counts')
            winners=best(batch,seq)
            for (p,l),(a,price) in zip(batch,winners,strict=True):
                if a is not None:
                    a.verify(p)
                    check(price>=0 and len(a.gates)<=l,'unverified')
            stats.update(c)
    print(json.dumps(stats))


if __name__=='__main__':test()
