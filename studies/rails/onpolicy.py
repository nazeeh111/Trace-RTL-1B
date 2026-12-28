"""Collect further hardware labels from programs proposed by frozen models.

Decoding acts on individual circuit junctions. To expose counterfactuals
around a low-energy but underobserved policy, condition a connected part
of the graph on a different assignment, solve the remaining junctions,
then measure the separate and combined changes. No score from an
evaluation parent is eligible as a training label.
"""
from emitters import (code as engine,generate,decode_fixed,restore,organize,base,torch,
            raw,sha,require,Path,json,cpu,Counter,argparse,load,materialize,
            library,equivalence,random)
from probe import (arms,db_open,zlib,time,measure,stamp,resource,code as instrument)
from potentials import energies,total
from minsum import solve


def code():return sha(Path(__file__).read_bytes()+(engine()+instrument()).encode())


def intervene(w,block,model,plan,rng):
    f=energies(model,w,block)
    n=w.latent
    neighbors=[{i} for i in range(n)]
    for t in f:
        for v in t.ids:neighbors[v].update(t.ids)
    center=rng.randrange(n)
    group={center}
    target=rng.randrange(1,max(2,1+n//2))
    while len(group)<target:
        candidates=set.union(*(neighbors[i] for i in group))-group
        if not candidates:break
        group.add(rng.choice(sorted(candidates)))
    price=[]
    for value in range(9):
        trial=tuple(value if j in group else x for j,x in enumerate(plan))
        if trial!=plan:price.append((total(f,trial),trial))
    price.sort()
    # Select a low-cost challenger before observing the measurement.
    chosen=rng.choice(price[:min(4,len(price))])[1]
    conditioned=[q.condition(set(range(n))-group,chosen) for q in f]
    # solve() initializes from uniform assignments. Frozen coordinates
    # no longer appear, so reinstall them in the result explicitly.
    result,_=solve(conditioned,n,cap=4)
    left=tuple(plan[j] if j in group else result[j] for j in range(n))
    final=tuple(chosen[j] if j in group else result[j] for j in range(n))
    require(total(f,final)<=total(f,chosen)+1.e-6,'conditioned optimum')
    return chosen,left,final


def setup(r,model,lib,a):
    rng=random.Random('implied.1.'+r['digest'])
    style=rng.choice(('free','blank','steady'))
    b=materialize(r,lib,style)
    n=r['width']-1
    deadline=rng.choice((17,20,23,26,29))
    w,plan,z=generate(n,b,model,deadline,a.span)
    pure=True
    if w.latent<2:
        w=organize(base(n,'bk'))
        plan,_=decode_fixed(w,b,model)
        pure=False
    adjusted,_=decode_fixed(w,b,model)
    classic,_=decode_fixed(w,b,None)
    x,y,both=intervene(w,b,model,adjusted,rng)
    tokens={'rollout':plan,'static':classic,'pair.0':adjusted,'pair.1':x,'pair.2':y,'pair.3':both}
    for j in (0,1,2,3):tokens['all.'+str(j)]=(j,)*w.latent
    actions,pool=arms(w,b,tokens.items())
    q=dict(style=style,network=w.network().parts,actions=actions,latent=w.latent,
             parent=r['digest'],witness=b.witness,cols=b.cols,pure=pure,deadline=deadline)
    return q,pool


def protocol(book,a):
    return dict(source=sha(raw(book)),engine=code(),model=sha(a.model.read_bytes()),
                span=a.span,flow=stamp())


def collect(a):
    torch.set_num_threads(1)
    model,info=restore(a.model)
    require(info['meta']['end']<=a.start,'same training parent')
    b=load(a.book)
    lib=library()
    d=db_open(a.output,protocol(b,a))
    count=Counter()
    for i,r in enumerate(b['parts']['train'][a.start:a.end],a.start):
        if i%a.lanes!=a.lane:continue
        key=(r['digest'],'train',i)
        hit=d.execute('select item from attempts where parent=? and fold=? and idx=?',key).fetchone()
        if hit:v=json.loads(zlib.decompress(hit[0]))
        else:
            t=cpu()
            wall=time.monotonic()
            item,pool=setup(r,model,lib,a)
            identity=sha(raw(item))
            nodes=equivalence(r,pool)
            prep=cpu()-t
            metrics=measure(pool)
            v=dict(parent=r['digest'],item=item,seal=identity,nodes=nodes,proposal=prep,metrics=metrics,
                   cpu=cpu()-t,wall=time.monotonic()-wall)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),3)))
        require(v['parent']==r['digest'] and v['seal']==sha(raw(v['item'])),'receipt')
        obs=v['metrics']
        p=v['item']['actions']
        count.update(n=1,graphs=len(obs),cpu=v['cpu'],wall=v['wall'],build=v['proposal'],
                 pure=int(v['item']['pure']),changed=int(p['rollout']['graph']!=p['static']['graph']),
                 bad=sum('area' not in z for z in obs.values()),
                 timing=sum(z.get('slack',0)<0 for z in obs.values()))
        areas={k:obs[q['graph']]['area'] for k,q in p.items() if obs[q['graph']].get('slack',-1.)>=0}
        if 'rollout' in areas and 'static' in areas:
            delta=100*(1-areas['rollout']/areas['static'])
            count.update(eligible=1,gain=delta,win=int(delta>0),loss=int(delta<0))
        if count['n'] in (1,4) or count['n']%16==0:print(i,dict(count),flush=True)
    print('total',dict(count),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('book','model','output'):p.add_argument(key,type=Path)
    for k,v in dict(lanes=1,lane=0,start=1024,end=1536,span=9).items():
        p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())
