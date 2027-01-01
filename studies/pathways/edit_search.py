"""Construct, cofactor and rewrite a program without area or timing labels.

Closed decoding writes all three expressions before asking whether they
preserve the joint outputs. In constrained decoding the writer chooses
the locations first. An exact join is only allowed at those locations.
A second step is recomputed on each child, including a child that first
increases the gate count. A scorer may look at the resulting local DAG.
No score certifies a submission.
"""
from editor_fit import (GateWriter,torch,np,Path,sha,raw,check,freeze,json,cpu,
                       resource,restore,action_score,NEG)
from two_holes import (step,ABSENT,AUX,joined,splice,unpack,openings,Problem,Solution,
                          replay,Counter)
from program_state import (N,action,encode_expr,describe)
from local_moves import token
from cutmap import mapcuts
from dataclasses import dataclass,asdict
import editor_fit,local_moves,cutmap,hashlib
import time


def code():
    return sha(Path(__file__).read_bytes()+(editor_fit.code()+local_moves.code()+cutmap.code()).encode())


def inputs(s):
    return [torch.from_numpy(v)[None].long() if k=='holes' else torch.from_numpy(v)[None].float()
            for k,v in s.data().items()]


def checked_move(h,tokens):
    """A direct proposal may be illegal. Never complete it with a teacher."""
    aux,u,v=map(encode_expr,tokens)
    z=h.relation
    vals=dict(zip(h.labels,z.inputs,strict=True))
    def apply(q):
        if q<2048:return (0 if q<0 else vals[q>>1])^(z.mask if q&1 else 0)
        a,b,k,s=unpack(q)
        return step(a,b,k,vals,z.mask)^(z.mask if s else 0)
    if aux!=ABSENT:vals[AUX]=apply(aux)
    a,b=apply(u),apply(v)
    if not z.valid(a,b):return None
    return aux,u,v,h.flags(a,b)


def grammar(logits,labels,j,shared):
    """Highest-scoring token components on the legal structural domain."""
    op,sgn,first,second=logits
    valid=(0,3,4,5,6,7) if j==0 else ((2,3,4,5,6,7) if shared else (1,2,3,4,5,6,7))
    k=max(valid,key=lambda q:op[q])
    if k==0:return [0,-1,-1,-1]
    sign=int(sgn[1]>sgn[0]) if j else 0
    if k==1:return [1,sign,-1,-1]
    if k==2:return [2,sign,AUX if shared else max(labels,key=lambda a:first[a]),-1]
    if shared:return [k,sign,max(labels,key=lambda a:first[a]),AUX]
    a,b=max(((a,b) for a in labels for b in labels if a<b),
            key=lambda t:first[t[0]]+second[t[1]])
    return [k,sign,a,b]


def write(model,encoded,locs,s):
    q,bank,available,_=model.context(encoded,torch.tensor(locs)[None])
    tokens=[[] for _ in locs]
    for j in range(3):
        heads=[v[0].tolist() for v in model.predict(q,bank,available,j)]
        next_token=[]
        for i,k in enumerate(locs):
            row=grammar([h[i] for h in heads],s.rows[k].labels,j,
                 bool(j and tokens[i][0][0]>0))
            next_token.append(row)
            tokens[i].append(row)
        if j!=2:
            current=torch.tensor(next_token)[None]
            q,z=model.consume(q,bank,current)
            if j==0:
                bank=torch.cat((bank,z.unsqueeze(2)),2)
                available=available.clone()
                available[:,:,N]=current[:,:,0]>0
    return [(k,checked_move(s.rows[k],row)) for k,row in zip(locs,tokens,strict=True)]


@dataclass(frozen=True)
class Budget:
    locations:int=6
    keep:int=2
    cap:int=2
    limit:int=10
    tickets:int=3
    flavor:int=3
    def check(self):
        check(1<=self.locations<=45 and 1<=self.keep<=6 and 1<=self.cap<=12 and
              2<=self.limit<=10 and 1<=self.tickets<=3 and 1<=self.flavor<=3,'budget')


@dataclass(frozen=True)
class Rule:
    place:str='net'
    choose:str='policy'
    direct:bool=False
    greedy:bool=False
    def check(self):
        check(self.place in ('net','contract','level','blind','reverse','random','permuted') and
              self.choose in ('policy','likelihood','value','cost','area','gates','random','mixed') and
              (not self.direct or self.place=='net'),'policy')
    def learned(self):
        return (self.direct or self.place in ('net','permuted','reverse')
                or self.choose in ('policy','likelihood','value','mixed'))


@dataclass(frozen=True)
class Rewrite:
    gate:Solution
    at:tuple
    move:tuple
    flow:int
    key:bytes
    score:float

    def describe(self):
        return dict(program=[self.gate.gates,self.gate.roots],at=self.at,move=self.move,
                    flow=self.flow,score=self.score)


def order(s,rule,enc,rng):
    labels=list(range(len(s.rows)))
    if rule.place=='random':
        rng.shuffle(labels)
        return labels
    if rule.place in ('net','reverse','permuted'):
        scores=enc[-1][0,:len(labels)].numpy()
        if rule.place=='permuted':scores=scores[rng.permutation(len(scores))]
        if rule.place=='reverse':scores=-scores
        return sorted(labels,key=lambda j:-scores[j])
    if rule.place=='blind':return labels
    def priority(j):
        h=s.rows[j]
        if rule.place=='level':return (h.removed,h.j,h.i)
        return (h.removed+.8*bool(h.coupled)+h.freedom/(3*h.relation.mask.bit_count()),
                h.coupled)
    return sorted(labels,key=priority,reverse=True)


@torch.inference_mode()
def expand(p,w,net,rule,plan,exclude,stats,copies=4,seed=9187):
    """Only the current live program enters a decision."""
    if len(w.gates)<2:return []
    plan.check()
    rule.check()
    t=cpu()
    s=describe(p,w)
    enc=net.observe(*inputs(s)) if rule.learned() else None
    rng=np.random.default_rng(seed)
    locs=order(s,rule,enc,rng)[:plan.locations]
    stats.update(states=1,observed=len(s.rows),queried=len(locs),observe_cpu=cpu()-t)
    t=cpu()
    if rule.direct:
        group=write(net,enc,locs,s)
        stats.update(invalid=sum(v is None for _,v in group))
    else:
        group=[]
        for j in locs:
            rows,counts=joined(s.rows[j],plan.flavor,plan.cap,seed)
            stats.update(joined=sum(counts),strict=counts[1]+counts[3])
            group.extend((j,move) for move in rows)
    stats.update(tries=len(group),join_cpu=cpu()-t)
    t=cpu()
    n=len(p.inputs)
    seen={*exclude,token(n,w)}
    pool=[]
    for j,move in group:
        if move is None:continue
        z=splice(p,w,s.rows[j],move)
        key=token(n,z)
        if len(z.gates)>plan.limit or key in seen:continue
        seen.add(key)
        pool.append((j,move,z,key))
    stats.update(rebuilt=len(pool),splice_cpu=cpu()-t)
    if not pool:return []
    t=cpu()
    area=mapcuts([(n,x[2]) for x in pool],copies)[:,0]
    stats.update(cover_cpu=cpu()-t)
    z=rule.choose
    t=cpu()
    if z in ('policy','likelihood','value','mixed'):
        scores=[]
        for start in range(0,len(pool),128):
            rows=pool[start:start+128]
            indices=torch.tensor([[j for j,*_ in rows]])
            tokens=torch.tensor([[action(v) for j,v,_,_ in rows]])
            pred=net.replay(enc,indices,tokens)
            if z=='value':y=pred[-1]
            else:y=action_score(pred,indices,tokens,0. if z=='likelihood' else 1.)
            scores.extend(y[0].tolist())
        scores=np.array(scores)
        if z=='mixed':scores=scores-10.*area/max(1.,float(np.mean(area)))
    elif z=='area':scores=-area.astype(np.float64)
    elif z=='random':scores=rng.random(len(pool))
    elif z=='cost':scores=-np.array([item[2].charge() for item in pool])
    else:scores=-np.array([len(item[2].gates) for item in pool])
    check(len(scores)==len(pool) and np.isfinite(scores).all(),'nonfinite rank')
    out=[Rewrite(child,(s.rows[j].i,s.rows[j].j),move,int(flow),key,float(score))
         for (j,move,child,key),score,flow in zip(pool,scores,area,strict=True)]
    stats.update(policy_cpu=cpu()-t)
    return sorted(out,key=lambda r:(-r.score,r.flow,r.gate.charge(),r.key))


def solve(p,w,net,rule,plan,copies=4,seed=9187):
    start=cpu()
    stats=Counter()
    n=len(p.inputs)
    check(w.verify(p)==w and len(w.gates)<=plan.limit,'invalid start')
    parent=token(n,w)
    area=int(mapcuts([(n,w)],copies)[0,0])
    first=expand(p,w,net,rule,plan,(),stats,copies,seed)
    if rule.greedy:first=[q for q in first if q.flow<area]
    initial=first[:plan.keep]
    paths={a.key:(a,) for a in initial}
    for q in initial:
        sub=expand(p,q.gate,net,rule,plan,(parent,),stats,copies,seed)
        if rule.greedy:sub=[a for a in sub if a.flow<q.flow]
        for z in sub[:plan.keep]:
            paths.setdefault(z.key,(q,z))
    # One first step. Then prefer an actual descendant. Do not select
    # among second responses using any external tool or physical oracle.
    ordered=[]
    if initial:
        ordered.append((initial[0],))
        rest=[p for k,p in paths.items() if k!=initial[0].key]
        ordered.extend(sorted(rest,key=lambda chain:(len(chain)!=2,chain[-1].flow,
                                  -chain[-1].score,chain[-1].key))[:plan.tickets-1])
    for chain in ordered:
        check(all(z.gate.verify(p) for z in chain),'invalid chain')
    stats.update(offered=len(ordered),total_cpu=cpu()-start,nominated=len(paths))
    return ordered,dict(stats)

