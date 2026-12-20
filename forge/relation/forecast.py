"""Rank partial programs by the likelihood of a short remaining solution.

Each live state already yields a censored distribution over distances
two, three and longer. Use its discounted mass as a *one-step* value at
competition time only. Persist the actual policy log likelihood. Adding
the same potential to all local logits before log-softmax would cancel.
No additional network calls or terminal-oracle queries are allowed.
"""
from shrink import Work,terminal,finish_state,step,signed,oracle,torch,np,defaultdict
from search import solve
from collections import Counter
import math

class Forecast:
    def __init__(self,head,*,weight=1.,temperature=1.,mode='learned'):
        if not hasattr(head,'net') or not hasattr(head,'model'):raise ValueError('trained length predictor required')
        if not -4<=weight<=4 or not .1<=temperature<=4. or mode not in ('learned','arity','confidence','reverse','budget'):
            raise ValueError('priority settings')
        self.head=head
        self.model=head.model
        self.weight=weight
        self.temperature=temperature
        self.mode=mode
        self.statistics=Counter()
    def predict(self,batch):
        # Preserve compatibility with direct single-state consumers.
        return self.head.predict(batch)
    def score(self,inputs,remaining,rng,bonus):
        seen=[]
        def record(module,args,result):seen.append(result[1].detach())
        hook=self.head.net.register_forward_hook(record)
        try:lp,features=oracle(inputs,self.head,rng,bonus)
        finally:hook.remove()
        logq=torch.cat(seen)
        n=len(inputs[0][0])
        if logq.shape!=(len(inputs),3) or not torch.isfinite(logq).all():
            raise ValueError('distance head')
        if not torch.allclose(logq.logsumexp(1),torch.zeros(len(inputs)),atol=1.e-4):
            raise ValueError('invalid distance distribution')
        if self.mode=='arity':value=np.full(len(inputs),-n/6.)
        elif self.mode=='confidence':value=lp.max(1)
        else:
            cost=torch.arange(3).float()
            if self.mode=='budget':
                available=torch.as_tensor(remaining)[:,None]
                cost=.45*cost+2.5*((cost+2)>available)
            value=(logq-self.temperature*cost).logsumexp(1).numpy()
            if self.mode=='reverse':value=-value
        self.statistics.update(predictions=len(inputs),estimated_two=float(logq[:,0].exp().sum()))
        return lp,features,self.weight*value

def batch_plan(tasks,bounds,forecast,beam=4,seed=829,extra=0,limit=7,bonus=.55,policy=1):
    if not 1<=beam<=32 or not 2<=limit<=14 or policy!=1:raise ValueError('forecast scope')
    rng=np.random.default_rng(seed)
    solved=[{} for p in tasks]
    costs=[0]*len(tasks)
    earliest={}
    active=[Work(i,tuple(range(len(p.inputs))),p.inputs,(),0.) for i,p in enumerate(tasks)]
    while active:
        groups=defaultdict(list)
        for state in active:groups[len(state.x)].append(state)
        pending=defaultdict(list)
        for n,rows in groups.items():
            plans=terminal([(s.x,tasks[s.idx]) for s in rows])
            for s,t in zip(rows,plans,strict=True):
                stop=min(bounds[s.idx],limit)
                if t[2]>=-1:
                    sol=finish_state(s,t,tasks[s.idx])
                    if len(sol.gates)<=stop:
                        solved[s.idx].setdefault(sol,s.logp)
                        earliest.setdefault(s.idx,len(s.gates))
                elif n>=2 and len(s.gates)+1<stop:pending[n].append(s)
        children=defaultdict(dict)
        for n,states in pending.items():
            live=[s for s in states if len(s.gates)<earliest.get(s.idx,999)+extra]
            if not live:continue
            inputs=[(s.x,tasks[s.idx]) for s in live]
            room=[min(bounds[s.idx],limit)-len(s.gates) for s in live]
            scores,features,adjust=forecast.score(inputs,room,rng,bonus)
            for s,lp,feat,potential in zip(live,scores,features,adjust,strict=True):
                t=s.idx;costs[t]+=1
                mask=tasks[t].mask
                original={0,*(signed(q,mask) for q in s.x)}
                moves=children[t]
                taken=0
                for rank in np.argsort(-lp,kind='stable'):
                    if lp[rank]<-1000:break
                    pair,op=divmod(int(rank),5)
                    i,j=divmod(pair,n)
                    if i>=j:continue
                    y=step(i,j,op,s.x,mask)
                    if signed(y,mask) in original:continue
                    drop={i,j} if not feat[rank,0] else set()
                    x=tuple(a for k,a in enumerate(s.x) if k not in drop)+(y,)
                    pins=tuple(a for k,a in enumerate(s.live) if k not in drop)+(len(tasks[t].inputs)+len(s.gates),)
                    key=frozenset(signed(q,mask) for q in x)
                    path=s.logp+float(lp[rank])
                    priority=path+float(potential)
                    if key not in moves or priority>moves[key][0]:
                        seq=s.gates+((s.live[i],s.live[j],op),)
                        moves[key]=(priority,Work(t,pins,x,seq,path))
                    taken+=1
                    if taken>=beam+2:break
        active=[]
        for moves in children.values():
            chosen=sorted(moves.values(),key=lambda row:-row[0])[:beam]
            if forecast.weight and [s.gates for _,s in chosen]!=[s.gates for _,s in sorted(
                        moves.values(),key=lambda r:-r[1].logp)[:beam]]:
                forecast.statistics['changed_beams']+=1
            active.extend(s for _,s in chosen)
    return [[s for s in sorted(row,key=lambda s:(s.charge(),-row[s],s.gates,s.roots))]
            for row in solved],costs

def dispatch(requests,model,*,batch=96,**kwargs):
    if not (isinstance(model,tuple) and model[0]=='contract' and isinstance(model[2],Forecast)):
        return solve(requests,model,batch=batch,**kwargs)
    return contracted(requests,model[2],batch=batch,policy=model[1],**kwargs)

def contracted(requests,model,*,batch=96,**kwargs):
    if not isinstance(model,Forecast):
        from shrink import solve as ordinary
        return ordinary(requests,model,batch=batch,**kwargs)
    if not 1<=batch<=512:raise ValueError('batch')
    results=[];visits=[]
    for start in range(0,len(requests),batch):
        tasks,cost=zip(*requests[start:start+batch])
        rows,counts=batch_plan(tasks,cost,model,**kwargs)
        results.extend(rows);visits.extend(counts)
    return results,visits
