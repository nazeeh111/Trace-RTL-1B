"""Synthesize a new finite instruction set with no change to any weights.

Only the requested new truth tables extend the symbolic alphabet. Neural
and fixed writers use identical dynamic obligations. A separate symbolic
baseline can reprogram *all* training graphs and exhaustively try local
wire edits from the closest members. The interpreter is never softened.
"""
from function_net import *
import function_net
import descend
from capabilities import orient,assignments


def code():return sha(Path(__file__).read_bytes()+function_net.code().encode()+beam.code().encode())


@lru_cache(1)
def standard(base):return Spectrum.make(base)


@lru_cache(4)
def extended(base,other):
    require(tuple(sorted(set(base)))==base and tuple(sorted(set(other)))==other
        and not set(base)&set(other) and 1<=len(base)+len(other)<=MAX,'invalid domain')
    parent=standard(base)
    if not other:return parent
    added=Spectrum.make(other)
    require(added.modes==other,'new profile order')
    return Spectrum(base+other,parent.lookup|(added.lookup<<len(base)))


def enlarge(base,values):
    pairs=set(map(challenge,values))
    novel=tuple(sorted(pairs-set(base)))
    if len(novel)+len(base)>MAX:return None,None
    s=extended(base,novel)
    return s,s.demand(pairs)


def validate_key(key,rules,goal):
    # Directly test all constant settings for an instruction. Each
    # chosen setting must work on every row for both outputs.
    table=truth(key)
    for y,n in demand(goal,rules.modes):
        require(any(m.any() for m in orient(Rule(0,y,n,0,0),table)),'rejected final assignment')


def master(bank):
    return tuple(dict.fromkeys(decode_key(r) for r in bank['x']))


class Builder:
    def __init__(self,old,path,method):
        self.name=method
        self.old=tuple(map(tuple,old))
        self.weight=digest(path) if path else ''
        if method=='uniform':self.network=None
        elif method in ('unchanged','neighbor'):
            self.network=FunctionNet(old,'plain' if method=='unchanged' else 'nearest')
            self.network.initialize(path)
            self.network.eval()
        else:
            self.network,rec=restore_net(path)
            if method=='scramble':self.network.mode='permute'
            if method=='disable':self.network.mode='plain'
            if method=='hollow':self.network.mode='latent'
            require(self.network.old==self.old,'model alphabet')

    def write(self,s,goals,width=1,ceiling=50,seed=3319,jitter=.35):
        self.rules=s
        self.header={'modes':s.modes}
        if self.network is not None:self.network.attach(s.modes)
        policy=beam.Policy(width=width,lanes=1,ceiling=ceiling,noise=jitter if width>1 else 0.,
                   temperature=1.,view='uniform' if self.network is None else 'flat')
        with respect():
            out,stats=beam.solve(self,goals,policy,seed)
        for goal,answers in zip(goals,out,strict=True):
            for k in answers:validate_key(k,s,goal)
        return out,stats


def symbolic(rules,query,base,parents=4,steps=1,ceiling=50,reach=16):
    """Full training library plus a deterministic bounded graph rewrite.

    Distance counts unmet instructions at four Hamming radii. Quality
    ranks complete cells lexicographically by area, depth and pin count.
    """
    require(0<=steps<=3 and 1<=parents<=32 and reach>=1,'edit budget')
    tracker={}
    witnesses=set()
    total=Counter()
    def gather(x):
        g=descend.distance(x,query)
        c=gen.fee(x.meta)
        total.update(trials=len(x))
        feasible=(g[:,0]==0)&(x.meta[:,0]<=ceiling)
        ids=np.flatnonzero(feasible)
        for i in ids[np.argsort(c[ids],kind='stable')[:reach]]:
            k=descend.key_for(x.acts[i])
            tracker.setdefault(k,int(c[i]))
        penalty=g@np.array([10.,5.,3.,1.])+c/4096.
        order=np.argsort(penalty,kind='stable')[:max(12,parents*6)]
        for i in order:
            k=descend.key_for(x.acts[i])
            if k not in witnesses:
                pending[k]=float(penalty[i])
    pending={}
    gather(rules.evaluate(base))
    prior=sorted(tracker,key=lambda k:(tracker[k],k))[:reach]
    for step in range(steps):
        top=sorted(pending,key=lambda t:(pending[t],t))[:parents]
        for key in top:
            witnesses.add(key)
            del pending[key]
            x=rules.expand(key)
            total.update(expansions=1)
            gather(x)
    ranked=sorted(tracker,key=lambda k:(tracker[k],k))[:reach]
    for k in set(prior+ranked):validate_key(k,rules,query)
    def render(keys):
        return {k:(j,tracker[k],None) for j,k in enumerate(keys)}
    return render(prior),render(ranked),dict(total)


def row_hash(mask,pair):
    return sha(raw([mask,pair]))


def check(a):
    boot()
    d,c=domains.load(a.archive)
    old=tuple(map(tuple,c['base']))
    records=d['audit'].tolist()
    valid=[(m,r,(y,n)) for j,m,r,y,n in records if j==0][:a.n]
    base=master(d)
    print('known programs',len(base),len(valid),flush=True)
    choices={'net':a.net,'unchanged':a.parent,'neighbor':a.parent,'scramble':a.net,'uniform':None}
    team={k:Builder(old,h,k) for k,h in choices.items()}
    count=Counter()
    for mask,witness,pair in valid:
        s=extended(old,(pair,))
        t=mask|(1<<len(old))
        require(s.demand(demand(t,s.modes))==t and pair in s.modes,'projection')
        start=cpu()
        pure,best,charges=symbolic(s,t,base,steps=a.steps)
        print(row_hash(mask,pair)[:12],len(pure),len(best),charges,round(cpu()-start,4),flush=True)
        for k,b in team.items():
            (x,),info=b.write(s,[t],a.width,seed=3559)
            count[k]+=int(bool(x))
            print(k,len(x),info.get('states'),round(info['cpu'],5),flush=True)
    print('covered',dict(count),resource.getrusage(0).ru_maxrss,cpu(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('archive','net','parent'):p.add_argument(k,type=Path)
    for k,v in dict(n=5,width=48,steps=1).items():p.add_argument('--'+k,type=int,default=v)
    check(p.parse_args())
