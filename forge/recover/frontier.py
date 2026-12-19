"""Beam decoding under certified projections of the *observed* truth table.

For a proposed gate t(i,j), delete i,j from the next neural attention set
exactly when the remaining active divisors and t still determine the target
on every cared row. A feedback controller must prove the emitted circuit
against the full function before accepting any edit.
"""
from collections import defaultdict
from build import *

def projection(mask,i,j,k,active):
    removed=set()
    good,bad,partial=mask[i,j,[24+k,29+k,34+k]]
    other=mask[j,i,34+[0,2,1,3,4][k]]
    if good+bad>0:
        if bad==0:removed={i,j}
        elif partial==0:removed={i}
        elif other==0:removed={j}
    return tuple(t for h,t in enumerate(active) if h not in removed)

@torch.inference_mode()
def slim_scores(group,tasks,model,rng):
    n=len(group[0][1])
    length=max((tasks[s.task].care.bit_length()+63)//64 for s,_ in group)
    x=pack((s.signals[j] for s,active in group for j in active),length).reshape(len(group),n,length)
    y=pack((tasks[s.task].target&tasks[s.task].care for s,_ in group),length)
    c=pack((tasks[s.task].care for s,_ in group),length)
    info=features(x,y,c,40)
    if model=='random':
        out=rng.random((len(group),n,n,5))
        out[:,*np.tril_indices(n),:]=-1e4
        return out.reshape(len(group),-1),info
    if isinstance(model,str):
        net={'entropy':entropy_score,'fold':fold_score,'error':small_oracle}[model]
        f=40
    else:net=model;f=model.input.in_features
    logits=net(torch.from_numpy(info[:,:,:,:f]))
    return logits.log_softmax(1).numpy(),info

def compact(tasks,model,beam=4,seed=19):
    rng=np.random.default_rng(seed)
    answers=[None]*len(tasks)
    states=[(State(i,tuple(a&t.care for a in t.leaves),(),0.),tuple(range(len(t.leaves)))) for i,t in enumerate(tasks)]
    expanded=0
    while states:
        by=defaultdict(list)
        for s,active in states:
            t=tasks[s.task]
            if answers[s.task] is not None:continue
            sol=complete(s,t)
            if sol is not None and verify(t,sol):answers[s.task]=sol
            elif len(s.program)+1<t.budget and len(active)>=2:by[len(active)].append((s,active))
        buckets=defaultdict(dict)
        for n,pool in by.items():
            rest=[(s,a) for s,a in pool if answers[s.task] is None]
            for b in range(0,len(rest),96):
                group=rest[b:b+96]
                pred,info=slim_scores(group,tasks,model,rng)
                expanded+=len(group)
                for (s,active),dist,mask in zip(group,pred,info):
                    m=tasks[s.task].care
                    x=s.signals
                    used={0,*(key(a,m) for a in x)}
                    dst=buckets[s.task]
                    count=0
                    for z in np.argsort(-dist,kind='stable'):
                        if dist[z]<=-1000:break
                        ij,op=divmod(int(z),5)
                        i,j=divmod(ij,n)
                        a,b_=active[i],active[j]
                        v=simulate(op,x[a],x[b_],m)
                        token=key(v,m)
                        if token in used:continue
                        kept=projection(mask,i,j,op,active)+(len(x),)
                        ident=(frozenset(used|{token}),frozenset(key(x[q],m) for q in kept[:-1]))
                        value=s.logp+float(dist[z])
                        if ident not in dst or dst[ident][0].logp<value:
                            dst[ident]=(State(s.task,x+(v,),s.program+((a,b_,op),),value),kept)
                        count+=1
                        if count>=beam+2:break
        states=[]
        for bucket in buckets.values():
            states.extend(sorted(bucket.values(),key=lambda pair:-pair[0].logp)[:beam])
    return answers,expanded
