"""Wire goals consumed by the actual signed-gate constructor.

All arms use the same unmodified tuple relation and output checker.
Explicitly report CPU work for the trunk, hidden wire readout, gate
projection, terminal generation and final cost estimation separately.
"""
from construction import (sha,raw,check,np,cpu,resource,Counter,defaultdict,freeze,
    json,Path,torch,argparse,shape,predict,explore,restore,portable,prior,
    Solution,Problem,task,contextual,network,tm,Settings,empty)
from learn import MODES
from realize import exact_set,projected
from specification import candidates,step,signed
from dataclasses import dataclass,asdict
from functools import lru_cache
import realize
from programs import compact
import nominate,rivals,duel
from itertools import combinations


def code():
    return sha(Path(__file__).read_bytes()+(realize.code()+duel.code()).encode())


@dataclass(frozen=True)
class Strategy:
    kind:str='guided'
    gain:int=144
    root:int=16
    width:int=64
    slots:int=128
    rank:str='network'
    control:str='normal'
    slots_out:int=3
    projection:int=2

    def validate(self):
        check(self.kind in ('guided','project','compiled','hybrid','direct','dual','prefix') and
              self.control in ('normal','no_care','permute','uniform','logits') and
              self.rank in ('network','cut4','weighted','gates') and
              0<=self.root<=96 and -512<=self.gain<=512 and 1<=self.width<=64 and
              1<=self.slots<=512 and 0<=self.slots_out<=3 and 1<=self.projection<=16,'strategy')
        if self.kind in ('direct','dual'):
            check(self.control=='normal' and self.gain==0,'no implicit predictor')
        if self.kind=='dual':check(self.root==0,'classical control')


def weights(folder,mode,seed,validate_epoch=True):
    f=folder/(mode+'-'+str(seed))/'net.int8.safetensors'
    net,h=restore(f)
    meta=json.loads((f.parent/'training.json').read_bytes())
    cfg=h['config']
    check(h['epoch']==cfg['epochs'] and cfg['mode']==mode and cfg['seed']==seed and
          meta['config']==cfg and meta['files'][f.name]==sha(f.read_bytes()) and
          (not validate_epoch or cfg['epochs']==8) and h['format']=='int8','wire checkpoint')
    return net,meta['files'][f.name]


def price_model(root):
    files=sorted((root/'forest/crit85').glob('joint-*.int8.safetensors'))
    check(len(files)==3,'graph ensemble')
    return nominate.definition(files)


@lru_cache(12)
def instructions(n):
    return [(i,j,k) for i,j in combinations(range(n),2) for k in range(5)]


def top_pairs(p,rank):
    # Strong non-learning-at-depth comparator. Reuse exactly the
    # same signed probabilities as the sparse prior at depth zero.
    scores=rank.reshape(-1,4).max(1)
    seen={0,*[signed(x,p.mask) for x in p.inputs]}
    out=[]
    for j in np.argsort(-scores,kind='stable'):
        if int(scores[j])<=-4096:break
        v=step(*instructions(len(p.inputs))[j],p.inputs,p.mask)
        k=signed(v,p.mask)
        if k not in seen:
            seen.add(k)
            out.append((k,0,1024))
            if len(out)==9:break
    return out


def ask(batch,strategy,actor,net,feedback,stats):
    t=cpu()
    if strategy.kind in ('direct','dual'):
        rank=prior(batch,actor if strategy.root else None)
        plans=[[] for p in batch]
        stats['trunk_cpu']+=cpu()-t
        return plans,rank
    scratch=net is not None and net.spec['trunk']=='none' and strategy.control!='logits'
    if not scratch:
        check(actor is not None,'missing V4')
        rank,z,rt=contextual(batch,actor)
    else:
        z=np.zeros((len(batch),2*len(batch[0].inputs),48),np.float16)
        rank=prior(batch,actor if strategy.root else None)
    stats['trunk_cpu']+=cpu()-t
    t=cpu()
    if strategy.control=='logits':
        plans=[top_pairs(p,r) for p,r in zip(batch,rank,strict=True)]
    else:
        view=strategy.control
        plans=predict(batch,z,rank,net,'normal' if view=='no_care' else view,
                     feedback and view!='no_care')
    stats['readout_cpu']+=cpu()-t
    stats['goals']+=sum(map(len,plans))
    return plans,rank


def offers(batch,limit,actor,net,strategy,feedback=True,audit=False):
    strategy.validate()
    stats=Counter()
    count=[0]*len(batch)
    pools=[{} for _ in batch]
    default=[[] for _ in batch]
    check(1<=len(batch)<=64 and 1<=limit<=10 and (not strategy.root or actor is not None),'solver input')
    plans,rank=ask(batch,strategy,actor,net,feedback,stats)
    if strategy.kind in ('compiled','project','hybrid'):
        t=cpu()
        for j,(p,row) in enumerate(zip(batch,plans,strict=True)):
            exact=exact_set(p,[v for v,c,h in row],limit)
            options=list(exact)
            if strategy.kind!='compiled' and not exact:
                more,work=projected(p,row,width=strategy.projection,horizon=min(limit,9),cap=12)
                options.extend(more)
                stats.update({'projection_'+k:v for k,v in work.items()})
                count[j]+=work.get('expanded',0)
            for w in options:
                if len(w.gates)<=limit:pools[j][w.verify(p)]=1
            stats.update(projection_found=int(bool(pools[j])),exact_found=int(bool(exact)))
            if pools[j]:default[j].append(next(iter(pools[j])))
        stats['projection_cpu']+=cpu()-t
    if strategy.kind not in ('compiled','project'):
        for mode in (0,1):
            t=cpu()
            power=(strategy.gain if strategy.kind in ('guided','prefix','hybrid') else 0)
            if strategy.kind=='hybrid' and mode==0:power=0
            if strategy.kind=='prefix' and mode==0:power=0
            stream=explore(batch,limit,mode,rank,plans,power,root=strategy.root,
                           width=strategy.width,slots=strategy.slots,audit=audit)
            for j,(w,pool,c,metrics) in enumerate(stream):
                if w:
                    pools[j][w]=1
                    if w not in default[j]:default[j].append(w)
                for v in pool:pools[j][v]=1
                count[j]+=c[0]
                stats.update(calls=1,expanded=c[0],scored=c[1],terminal=c[4],retained=c[7],
                        distinct=c[8],truncated=int(c[8]>strategy.slots),predicted=metrics[0],
                        advanced=metrics[1])
            stats['solver_cpu']+=cpu()-t
    if strategy.kind=='dual':
        t=cpu()
        changes=[duel.change(p,'dual') for p in batch]
        setting=Settings(strategy.width,0,0,0,0,(0,1))
        extras,_,work,summary=tm.search([(q,limit) for q,f in changes],setting,None,empty(),strategy.slots)
        for j,((q,undo),rows) in enumerate(zip(changes,extras,strict=True)):
            for w in rows:pools[j][undo(w)]=1
            count[j]+=work[j]
        stats.update({k:summary[k] for k in ('expanded','scored','terminal','calls','truncated')})
        stats['solver_cpu']+=cpu()-t
    for j,pool in enumerate(pools):
        if pool and not default[j]:default[j].append(next(iter(pool)))
    stats.update(queries=len(batch),solved=sum(map(bool,pools)),programs=sum(map(len,pools)))
    return [list(v) for v in pools],default,count,stats

def choose(requests,pools,default,strategy,critic,copies):
    if not any(pools):return [[] for _ in pools]
    if strategy.rank=='cut4':
        out=rivals.order(requests,pools,default,4,copies,strategy.slots_out)
    else:
        out=nominate.order(requests,pools,default,strategy.rank,
                    critic if strategy.rank=='network' else None,copies,strategy.slots_out)
    return out


def solve(requests,actor,net,strategy,critic,copies=4,feedback=True,audit=False):
    strategy.validate()
    start=cpu()
    check(copies in (1,4) and len(requests)<=512,'word policy')
    out=[[] for _ in requests]
    work=[0]*len(out)
    stats=Counter()
    groups=defaultdict(list)
    for j,(p,l) in enumerate(requests):
        if not 2<=len(p.inputs)<=10 or not 1<=l<=10 or not 1<=p.mask.bit_count()<=256:
            stats['abstain']+=1
            continue
        groups[len(p.inputs),l].append((j,compact(p)))
    for (n,l),group in sorted(groups.items()):
        for pos in range(0,len(group),32):
            chunk=group[pos:pos+32]
            indices,batch=zip(*chunk)
            pools,default,count,tally=offers(batch,l,actor,net,strategy,feedback,audit)
            stats.update(tally)
            t=cpu()
            answers=choose([(v,l) for v in batch],pools,default,strategy,critic,copies)
            stats['rank_cpu']+=cpu()-t
            for idx,selected,c in zip(indices,answers,count,strict=True):
                original=requests[idx][0]
                check(len(selected)==len(set(selected))<=3 and all(
                    len(w.gates)<=l and w.verify(original).prune(n)==w for w in selected),'solution')
                out[idx]=selected
                work[idx]=c
    stats['total_cpu']=cpu()-start
    return out,work,dict(stats)

