"""Generate legal new code assignments, with optional fixed-width search.

Only a transition relation and role-independent seed go into generation.
The matched optimizer uses the same decoder and number of code slots
at every boundary. Report actual costs; a slot is not a CPU second.
"""
from predictor import (emit,Inputs,torch,represent,code as learned)
from coordinates import (sha,Path,raw,require,prices,construct,base,coding,
        possibilities,belongs,optimum,np,random,Counter,math,Universe)
from oracle import (sample,menus,response_code,expand,code as oracle)
import time


def code():return sha(Path(__file__).read_bytes()+(learned()+oracle()).encode())


def score_graph(net,features):
    if net is not None:
        with torch.inference_mode():return net(Inputs([features]))[-1].numpy().astype(np.float64)
    # An analytical reference: reward predicates pulled back frequently,
    # especially by an output, and favor low input complexity.
    x=features['x']
    demanded=np.bincount(features['receive'],weights=1.+4.*x[features['send'],0],minlength=len(x))
    return (np.log1p(demanded)-.7*x[:,12]-x[:,14]-.8*x[:,19]-.5*x[:,21]-1.)


def alternatives(m,scores,rng,limit,omit=()):
    require(len(scores)==len(possibilities(m)) and np.all(np.isfinite(scores)),'invalid logits')
    # At most K code sets are evaluated. No local cost queries are
    # made while composing or deduplicating the learned hypotheses.
    seen=set(omit)
    found=[]
    masks=possibilities(m)
    if m<=3:return ()
    for i in range(4*limit):
        if len(found)>=limit:break
        noise=0. if i<2 else (.22,.5,1.,1.6)[i%4]
        z=scores+noise*rng.gumbel(size=len(scores))
        order=np.argsort(-z,kind='stable')
        plan=expand(m,[masks[h] for h in order],int(i%2==1))
        if plan not in seen:
            seen.add(plan)
            found.append(plan)
    return tuple(found)


def equations(chain,features,values,limit,seed):
    require(8<=limit<=128,'width')
    direct=emit(features,values)
    rng=np.random.default_rng(seed)
    result=[]
    for t,pos,codeword in zip(chain.stages,features['positions'][:-1],direct[:-1],strict=True):
        m=t.count
        z=values[pos:pos+len(possibilities(m))]
        core=tuple(dict.fromkeys((*base(m),response_code(t),codeword)))
        extra=alternatives(m,z,rng,limit-len(core),core)
        options=core+extra
        if len(options)<limit and m>3:
            options=sample(m,random.Random(int(rng.integers(2**32))),limit,custom=options)
        require(len(options)<=limit and all(belongs(m,ids) for ids in options),'candidate set')
        result.append(options)
    return result+[((),)]


def search(chain,library,bias=0.):
    mat=[prices(t,library[i],library[i+1]) for i,t in enumerate(chain.stages)]
    path,best,regret=optimum(chain,library,bias=bias,matrices=mat)
    indices=[v.index(c) for v,c in zip(library,path,strict=True)]
    increases=[]
    forced=[]
    for i,(area,depth) in enumerate(mat):
        values=(area+depth*bias)[indices[i]]
        loss=values[indices[i+1]]-values.min()
        if loss>0:
            increases.append([i,float(loss)])
            gap=float(regret[i+1][values==values.min()].min())
            if gap>0:forced.append([i,gap])
    return path,dict(optimum=float(best),priority=bias,grows=increases,forced=forced,
                      menu_hash=sha(raw(library)),calls=sum(len(v) for v in library[:-1]),
                      transitions=sum(x.size for x,y in mat),slots=list(map(len,library)))


def generate(chain,role,*,net=None,bias=0.,limit=1,seed=439):
    tick=time.process_time()
    info=dict(calls=len(chain.stages),transitions=len(chain.stages))
    if role=='standard':
        require(limit==1 and isinstance(net,str),'standard code')
        plan=[coding(m,net) for m in chain.sizes]
    elif role=='response':
        require(limit==1 and net is None,'response code')
        plan=[response_code(t) for t in chain.stages]+[()]
    elif role=='random':
        require(net is None and limit>=8,'sampling')
        plan,info=search(chain,menus(chain,limit,seed),bias)
    elif role in ('actor','analytic'):
        require((net is None)==(role=='analytic'),'actor')
        features=represent(chain)
        z=score_graph(net,features)
        if limit==1:plan=emit(features,z)
        else:plan,info=search(chain,equations(chain,features,z,limit,seed),bias)
    else:raise ValueError('policy')
    graph,summary=construct(chain,plan)
    info.update(program=plan,result=summary,cpu=time.process_time()-tick)
    return graph,info


def canonical(chain):
    """An independent Shannon construction of the source truth functions."""
    from coordinates import Graph
    g=Graph(chain.pins)
    g.out=[None]*chain.outputs
    # For each observed port, compose its suffix response in reverse.
    requests={}
    for t in reversed(chain.stages):
        labels={k:[v[j] for j in t.destinations] for k,v in requests.items()}
        for port,tt in zip(t.ports,t.values,strict=True):
            labels[port]=[(tt>>i)&1 for i in range(t.rows)]
        requests={}
        for k,wires in labels.items():
            for pin in t.inputs:
                wires=[g.MUX(2*pin,a,b) for a,b in zip(wires[::2],wires[1::2],strict=True)]
            require(len(wires)==t.count,'backward synthesis')
            requests[k]=wires
    g.out=[requests[i][0] for i in range(chain.outputs)]
    return g.prune()


def equivalent(chain,graphs):
    u=Universe(chain.order,cap=360000)
    expected=u.load(canonical(chain))
    for g in graphs:require(u.load(g)==expected,'wrong circuit')
    return len(u.nodes)
