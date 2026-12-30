"""Construct programmable cells in parallel over exact prefix obligations.

Each queue shares one language, instruction set and pin budget. Every
token describes part of the final DAG. An instruction is removed only
when no single control setting can still satisfy all rows on both outputs,
even with arbitrary logic on the remaining frontier. This relaxation is
exact when the program is complete. Recheck its actual truth tables.
"""
from decode_cells import (Path,sha,raw,gen,Decoder,torch,np,json,cpu,require,Counter,
        argparse,decode,pack,unpack,fee,restore,read,boot,resource,code as base)
from rollouts import Bank
from dataclasses import dataclass,asdict
from collections import defaultdict

START=gen.START
NT=gen.NT
# (symbolic cost, programmable input count, state depth).
INTENTS=((40,5,2),(36,4,2),(42,6,2),(39,5,3),(37,4,3),(44,7,3),(42,5,2),(40,6,2))


def code():return sha(Path(__file__).read_bytes()+base().encode())


@dataclass(frozen=True)
class Policy:
    width:int=64
    lanes:int=4
    ceiling:int=46
    noise:float=.0
    temperature:float=.86
    reward:float=0.
    view:str='normal'

    def check(self):
        require(1<=self.width<=512 and 1<=self.lanes<=len(INTENTS) and self.width%self.lanes==0
            and .1<=self.temperature<=8 and 0<=self.noise<=20 and 30<=self.ceiling<=64 and
            -5<=self.reward<=5 and self.view in ('normal','blind','flip','flat','uniform'),
            'invalid decoding budget')


def prompts(targets,modes,policy):
    shared=torch.tensor(np.array([gen.specify(int(q),modes) for q in targets]))
    goal=shared.repeat_interleave(policy.lanes,0)
    cost,control,depth=torch.tensor(INTENTS[:policy.lanes]*len(targets)).T
    cond=gen.condition(goal,cost,control,depth)
    if policy.view=='blind':cond[:,:-3]=0
    elif policy.view=='flip':cond[:,:-3]=cond[:,:-3].roll(len(modes)//2,1)
    elif policy.view=='flat':cond[:,-3:]=0
    return cond


def allocate(groups,alive,scores,priority,width):
    # Keep the highest scoring paths per problem and intent. The
    # deterministic original order is the final tie-break. A finished
    # program leaves the beam and cannot generate further actions.
    g=groups[alive]
    if not len(g):return np.zeros(0,np.int64)
    require(bool((g[1:]>=g[:-1]).all()),'beam order')
    boundaries=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1,len(g)]
    chosen=[]
    for lo,hi in zip(boundaries[:-1],boundaries[1:],strict=True):
        v=priority[lo:hi].reshape(-1)
        available=np.flatnonzero(np.isfinite(v))
        if not len(available):continue
        order=np.argsort(-v[available],kind='stable')[:width]
        chosen.extend((lo*NT+available[order]).tolist())
    ids=np.array(chosen,np.int64)
    require(np.isfinite(scores.reshape(-1)[ids]).all(),'infeasible edge')
    return ids


@torch.inference_mode()
def solve(dec,requests,policy,seed=3079):
    policy.check()
    t=cpu()
    targets=np.array(requests,np.uint32)
    modes=dec.header['modes']
    require(1<=len(targets)<=256 and (targets>0).all() and
        int(targets.max())<1<<len(modes) and 1<=len(modes)<=32,'task size')
    group=np.arange(len(requests)*policy.lanes,dtype=np.int64)
    z=np.repeat(targets,policy.lanes)
    cond=prompts(targets,modes,policy)
    rng=np.random.default_rng(seed)
    prefix=np.zeros((len(group),0),np.uint8)
    previous=torch.full((len(group),1),START,dtype=torch.long)
    hidden=None
    scores=np.zeros(len(group))
    accepted=defaultdict(dict)
    counts=Counter()
    for step in range(gen.STEPS+1):
        if not len(group):break
        before=cpu()
        ctx,hits,n=gen.unique_context(modes,prefix)
        counts.update(prefix_s=cpu()-before,proof=n)
        for i in np.flatnonzero(ctx[:,0]==2):
            j,lane=divmod(int(group[i]),policy.lanes)
            key=bytes(prefix[i])
            counts.update(complete=1)
            entry=(float(scores[i]),lane)
            accepted[j][key]=max(entry,accepted[j].get(key,entry))
        live=np.flatnonzero(ctx[:,0]!=2)
        if not len(live):break
        require(step<gen.STEPS,'unfinished stack')
        counts.update(states=len(live))
        idx=torch.from_numpy(live)
        state=ctx[live]
        values=hits[live].astype(np.uint32)
        goals=z[group[live]]
        if policy.view=='uniform':
            logits=np.zeros((len(live),NT))
        else:
            before=cpu()
            memory=None if hidden is None else tuple(t.index_select(1,idx) for t in hidden)
            inputs=(previous.index_select(0,idx),torch.from_numpy(state[:,None]),
                    cond.index_select(0,torch.from_numpy(group[live])))
            if isinstance(dec.network,gen.Writer):
                facts=gen.evidence(values[:,None],goals)
                inputs=(*inputs,torch.from_numpy(facts))
            out,_,hidden=dec.network(*inputs,memory)
            logits=out[:,0].numpy().astype(float)/policy.temperature
            counts.update(network_s=cpu()-before,network=len(live))
        require(np.isfinite(logits).all(),'nonfinite prediction')
        gen.restrict(logits,state.astype(int),policy.ceiling)
        logits[values&goals[:,None]!=goals[:,None]]=-np.inf
        lse=np.logaddexp.reduce(logits,axis=1)
        counts.update(blocked=int((~np.isfinite(lse)).sum()),
                      actions=int(np.isfinite(logits).sum()))
        transitions=logits+(scores[live]-np.where(np.isfinite(lse),lse,0.))[:,None]
        priority=transitions.copy()
        if policy.reward:
            # Prefer options still permitting incidental instructions.
            # No archive of complete circuits is needed.
            priority+=policy.reward*np.bitwise_count(values).astype(float)/len(modes)
        if policy.noise:
            priority+=policy.noise*rng.gumbel(size=priority.shape)
        select=allocate(group,live,transitions,priority,policy.width//policy.lanes)
        parents,tokens=np.divmod(select,NT)
        scores=transitions.reshape(-1)[select]
        take=live[parents]
        group=group[take]
        prefix=np.concatenate([prefix[take],tokens.astype(np.uint8)[:,None]],axis=1)
        if hidden is not None:
            hidden=tuple(v.index_select(1,torch.from_numpy(parents)) for v in hidden)
        previous=torch.from_numpy(tokens[:,None])
    counts['generate_s']=cpu()-t
    results=[]
    for j,goal in enumerate(requests):
        rows=accepted[j]
        order=sorted(rows,key=lambda v:(-rows[v][0],v))
        keys=[pack(decode(path)) for path in order]
        out={}
        if keys:
            assessment=dec.rules.evaluate(keys)
            costs=fee(assessment.meta)
            for i,key in enumerate(keys):
                require(int(assessment.masks[i,0])&int(goal)==int(goal)
                    and unpack(key).cost<=policy.ceiling,'independent truth check')
                out.setdefault(key,(i,int(costs[i]),rows[order[i]][0]))
        results.append(out)
    counts.update(distinct=sum(map(len,results)),covered=sum(map(bool,results)),cpu=cpu()-t)
    return results,dict(counts)


def test(a):
    boot()
    setup=cpu()
    dec=Decoder(a.net)
    corpus=Bank(a.corpus,dec)
    targets=[]
    for row in read(a.book)['parts']['train']:
        z=dec.target(restore(row))
        if z and z not in targets:targets.append(z)
        if len(targets)>=a.n:break
    require(len(targets)==a.n,'requests')
    print('start',code(),dec.digest,a.n,round(cpu()-setup,4),flush=True)
    for view in a.view:
        policy=Policy(a.width,a.lanes,a.ceiling,a.noise,a.temperature,a.reward,view)
        stats=Counter()
        for i in range(0,len(targets),a.batch):
            goals=targets[i:i+a.batch]
            proposals,v=solve(dec,goals,policy,a.seed+i)
            stats.update(v)
            if a.width==1 and policy.view=='normal' and not policy.noise and not policy.reward:
                expected,_=dec.draw(goals,1,a.seed+i)
                require([set(r) for r in proposals]==[set(r) for r in expected],'greedy mismatch')
            for q,options in zip(goals,proposals,strict=True):
                prior=corpus.lookup(q,1)
                new=[k for k in options if not corpus.describe(k)['seen']]
                better=bool(options and (not prior or min(p for j,p,l in options.values())<prior[0][1]))
                stats.update(requests=1,novel=len(new),unseen=bool(new),cheaper=better)
            print(view,i,{k:round(v,4) for k,v in stats.items()},resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('net','corpus','book'):p.add_argument(k,type=Path)
    for k,v in dict(width=64,lanes=4,ceiling=46,temperature=.86,reward=0.,noise=.0,
                    n=96,batch=8,seed=3079).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--view',nargs='+',default=['normal'])
    test(p.parse_args())
