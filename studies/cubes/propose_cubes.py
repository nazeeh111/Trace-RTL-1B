"""One-shot and search policies with the same transition synthesis code.

All roles have access to static component analysis. The generated role
allocates part of its budget to predicted ternary signals rather than
a static partition. Each policy has a candidate ceiling at every layer.
"""
from components import (standard,library,split,derivations,prices,optimum,Counter,
        reconstruct,Path,sha,require,np,time,random,raw,construct,load,math)
from relational import legal,tuples,full,remaining,separates_pairs
from correlate import (infer,new_queries,layers,generate,restore,torch,code as network)
from programs import equivalent


def code():return sha(Path(__file__).read_bytes()+network().encode())


def equations(c,role,net=None,partial=True):
    if role=='model':
        require(net is not None,'missing network')
        x,z=infer(net,c,partial)
    else:
        require(net is None and role in ('scatter','semantic'),'unknown policy')
        x=new_queries(c,partial)
        data=x['tests']
        if role=='scatter':z=np.zeros(len(data))
        else:
            # Prefer persistent wires and truth-table literals which
            # distinguish many pairs. Penalize distinct input cofactors.
            z=1.8*data[:,5]+.6*data[:,8]-3.*data[:,13]-1.1*data[:,9]+1.2*data[:,19]+.5*data[:,20]
            z-=3.+.25*data[:,0]
    return list(layers(x,z)),len(z)


def new_terms(m,words,values,rng,slots,omit):
    if m<3:return ()
    # Sample a ranking of partial predicates, not whole code indices.
    unseen=dict.fromkeys(omit)
    solutions=[]
    for i in range(max(16,slots*4)):
        if len(solutions)>=slots:break
        noise=(0.,.38,.8,1.4,2.5)[i%5]
        signal=values if noise==0 else values+noise*rng.gumbel(size=len(values))
        weight=(0.,.9,2.,3.)[i%4]
        cut=0. if i%5 in (0,1) else 1.e8
        q=generate(m,words,signal,offset=cut,power=weight,extra=int(i%3==0))
        if q in unseen:continue
        unseen[q]=None
        solutions.append(q)
    return tuple(solutions)


def menus(c,role,net,cap,seed):
    require(8<=cap<=128,'candidate budget')
    rand=random.Random(seed)
    rng=np.random.default_rng(seed)
    rows=[]
    n=0
    if role in ('classic','total'):
        rows=[library(c,i,cap,rand,free=role=='classic') for i in range(len(c.sizes))]
    else:
        graphs,n=equations(c,role,net)
        for i,(m,words,values) in enumerate(graphs):
            core=library(c,i,max(6,cap//2),rand,free=True)
            choices=new_terms(m,words,values,rng,cap-len(core),core)
            layer=core+choices
            if len(layer)<cap:
                layer=tuple(dict.fromkeys((*layer,*library(c,i,cap,rand))))[:cap]
            rows.append(layer)
    require(len(rows)==len(c.sizes) and all(1<=len(a)<=cap for a in rows),'too many options')
    return rows,n


def construct_solution(c,role,net=None,cap=1,seed=9301,effort=1,bias=0.,power=0.):
    tick=time.process_time()
    details=dict(queries=0,growth=[],forced=[],calls=len(c.stages),pairs=len(c.stages))
    if cap==1:
        if role in ('binary','gray','prefix','omit','onehot'):plan=[full(m,role) for m in c.sizes]
        elif role=='components':
            plan=[derivations(split(c,i)[0])[0] for i in range(len(c.sizes))]
        else:
            z,n=equations(c,role,net)
            plan=[generate(m,w,q,power=power) for m,w,q in z]
            details['queries']=n
    else:
        trial,n=menus(c,role,net,cap,seed)
        costs=prices(c,trial,effort)
        plan,value,regret=optimum(c,trial,matrices=costs,bias=bias)
        sequence=[p.index(v) for p,v in zip(trial,plan,strict=True)]
        details.update(queries=n,calls=sum(map(len,trial[:-1])),pairs=sum(a.size for a,b in costs),
                       slots=list(map(len,trial)),pool=sha(raw(trial)),value=value)
        for i,(a,b) in enumerate(costs):
            row=(a+b*bias)[sequence[i]]
            gap=float(row[sequence[i+1]]-row.min())
            if gap>0:
                details['growth'].append((i,gap))
                effect=float(regret[i+1][row==row.min()].min())
                if effect>0:details['forced'].append((i,effect))
    g,result=construct(c,plan,effort)
    if cap>1:require(abs(result['units']+result['bound']*bias-value)<1.e-5,'path implementation')
    return g,dict(program=plan,result=result,cpu=time.process_time()-tick,**details)

