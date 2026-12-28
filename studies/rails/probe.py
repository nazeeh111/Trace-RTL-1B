"""Network interventions with common function, topology and local logic.

Each training set contains four conventional choices, full-column
switches and matched local changes. Only assignment of the intermediate
two-bit codes is allowed to vary between treatments. Log the full output
charges, timing labels and the initial and final costs of coupled edits.
"""
from lattice import (load,restore,library,materialize,base,explore,circuit,organize,Network,
              require,unpack,json,sha,raw,cpu,time,random,STYLES,Counter,OUTPUT,synthesize,
              argparse,resource,Path,equivalence,code as support)
from basis import db_open,zlib,stamp
from feedback import measure,code as mapped


def code():return sha(Path(__file__).read_bytes()+(mapped()+support()).encode())


def prepare(r,lib):
    rng=random.Random('rails.1.'+r['digest'])
    kind=rng.choice(STYLES)
    block=materialize(r,lib,kind)
    n=r['width']-1
    value=rng.random()
    if value<.55:net=base(n,'bk')
    elif value<.75:net=base(n,'sk')
    elif value<.86:net=base(n,'ks')
    else:net=explore(n,rng,rng.uniform(.32,.87))
    if len(net.parts)==n:net=base(n,'bk')
    w=organize(net)
    return w,block,kind,rng


def treatments(w,rng,samples):
    n=w.latent
    require(n>=1,'no intervals')
    # Uniform algebraic strategies and ordinary carry realizations.
    for r in (0,1,2,3):yield 'all.'+str(r),tuple([r]*n)
    for r in rng.sample(range(4,9),2):yield 'dup.'+str(r),tuple([r]*n)
    # Compare two linked edits separately and together. Use the same
    # input field, including on the unmodified intervals of the pair.
    j=rng.randrange(w.latent)
    refs={x-w.length-1 for x in w.edges[j] if x>w.length}
    refs.update(k for k,p in enumerate(w.edges[:w.latent]) if j+w.length+1 in p)
    i=rng.choice(sorted(refs)) if refs else rng.randrange(w.latent)
    if i==j:i=(i+1)%w.latent
    center=tuple(rng.randrange(OUTPUT) for _ in range(n))
    if rng.randrange(2):center=(rng.randrange(4),)*n
    first=(center[i]+rng.randrange(1,OUTPUT))%OUTPUT
    second=(center[j]+rng.randrange(1,OUTPUT))%OUTPUT
    for z in range(4):
        v=list(center)
        if z&1:v[i]=first
        if z&2:v[j]=second
        yield 'pair.'+str(z),tuple(v)
    for t in range(samples):
        if t%2:
            by={}
            for start,stop in w.cells[:n]:
                length=stop-start+1
                if length not in by:by[length]=rng.randrange(OUTPUT)
            codes=tuple(by[y-x+1] for x,y in w.cells[:n])
        else:
            pool=rng.sample(range(OUTPUT),rng.randrange(2,6))
            codes=tuple(rng.choice(pool) for _ in range(n))
        yield 'mix.'+str(t),codes


def arms(w,block,tokens):
    actions={}
    pool={}
    width=w.length+1
    for k in ('mux','generate'):
        from experiments import cells
        graph=block.graph(width,w.network(),cells(w.network(),k,random.Random(0)))
        h=sha(graph.binary())
        pool[h]=graph
        actions[k]=dict(graph=h,program=None,size=graph.score())
    for name,program in tokens:
        g=circuit(w,program,block)
        h=sha(g.binary())
        pool[h]=g
        triples=w.tokenization(program)
        size=sum(synthesize(*tr).size for tr in triples)
        actions[name]=dict(graph=h,program=program,size=g.score(),local=size)
    return actions,pool


def setup(r,lib,a):
    w,b,kind,rng=prepare(r,lib)
    actions,pool=arms(w,b,treatments(w,rng,a.samples))
    metadata=dict(style=kind,network=w.network().parts,actions=actions,latent=w.latent,
               parent=r['digest'],witness=b.witness,cols=b.cols)
    return metadata,pool


def trial(r,lib,a):
    t=cpu()
    start=time.monotonic()
    v,pool=setup(r,lib,a)
    mark=sha(raw(v))
    nodes=equivalence(r,pool)
    prep=cpu()-t
    metrics=measure(pool)
    require(set(metrics)==set(pool),'missing outcome')
    return dict(item=v,seal=mark,nodes=nodes,metrics=metrics,proposal=prep,
            wall=time.monotonic()-start,cpu=cpu()-t,parent=r['digest'])


def protocol(b,a):return dict(engine=code(),parents=sha(raw(b)),samples=a.samples,flow=stamp())


def collect(a):
    book=load(a.book)
    lib=library()
    data=db_open(a.output,protocol(book,a))
    counts=Counter()
    for i,r in enumerate(book['parts']['train'][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        key=r['digest'],'train',i
        old=data.execute('select item from attempts where parent=? and fold=? and idx=?',key).fetchone()
        if old:z=json.loads(zlib.decompress(old[0]))
        else:
            require(not a.check,'incomplete record')
            z=trial(r,lib,a)
            with data:data.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(z),4)))
        q=z['item']
        require(sha(raw(q))==z['seal'] and r['digest']==z['parent']==q['parent'],'wrong attempt')
        if a.check:
            check,pool=setup(r,lib,a)
            require(raw(check)==raw(q) and equivalence(r,pool)==z['nodes'],'changed attempt')
        obs=z['metrics']
        counts.update(n=1,graphs=len(obs),cpu=z['cpu'],wall=z['wall'],positions=q['latent'],
                    misses=sum(t.get('slack',1.)<0 for t in obs.values()),
                    failure=sum('area' not in t for t in obs.values()))
        clean={k:obs[v['graph']]['area'] for k,v in q['actions'].items()
              if obs[v['graph']].get('slack',-1)>=0}
        classic=[v for k,v in clean.items() if k in ('mux','generate') or k.startswith('all.')]
        if classic:
            counts.update(eligible=1,wins=int(min(clean.values())<min(classic)),
                          gap=100*(1-min(clean.values())/min(classic)))
        pair=[clean.get('pair.'+str(j)) for j in range(4)]
        if all(pair):
            u,v,w,x=pair
            counts.update(pairs=1,interactions=int(abs(x+u-v-w)>1.e-4),
                 both=int(x<u<min(v,w)),one=int(x<u<max(v,w)))
        if counts['n'] in (1,4,12) or counts['n']%24==0:print(i,dict(counts),flush=True)
    print('total',dict(counts),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','output'):p.add_argument(k,type=Path)
    p.add_argument('--check',action='store_true')
    for k,v in dict(lanes=1,lane=0,start=0,end=1024,samples=3).items():p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())
