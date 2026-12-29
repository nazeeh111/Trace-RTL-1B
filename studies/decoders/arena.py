"""Study whole decoder rewriting on controls and exposed processor blocks.

The traditional and neural arms receive identical initial expansions,
final extractor, validation and implementation mapping. None of the new
families is used to fit a network. This is a development experiment.
"""
from joint_program import (Graph,Counter,random,Path,sys,ROOT,sha,raw,settings,solver,
    cpu,initialize,batch,rebuild,require,eval_all,stamp,outcome,torch,json,db_open,
    zlib,time,resource,argparse,Compiler,defaults,supports,code as graphcode)
from adapt_word import module
from functools import reduce


def code():return sha(Path(__file__).read_bytes()+graphcode().encode())


def build(i):
    r=random.Random(42195349+i)
    kind=i%4
    n=4+(i//4)%5
    g=Graph(n)
    pins=list(range(2,2*n+1,2))
    r.shuffle(pins)
    vals=[p^r.randrange(2) for p in pins]
    def conjunction(lst):return reduce(g.AND,lst,1)
    def anyof(lst):return reduce(g.OR,lst,0)
    def term(mask,binary):
        return conjunction(x^(1-(binary>>k&1)) for k,x in enumerate(vals) if mask>>k&1)
    if kind==0:
        # Overlapping opcode cubes mapped into related control enables.
        keys=[term(sum(1<<x for x in r.sample(range(n),r.randint(2,n))),r.randrange(1<<n))
              for _ in range(2*n)]
        g.out=[anyof(r.sample(keys,r.randint(1,n))) for _ in range(n)]
    elif kind==1:
        # Arbitration with cancellation. Return granted index, any and
        # the enables of independently masked downstream banks.
        killed=vals.pop()
        winners=[]
        for k,x in enumerate(vals):
            y=conjunction((t^1 for t in vals[:k]))
            take=g.AND(y,x)
            winners.append(g.AND(killed^1,take) if r.choice([0,1]) else take)
        g.out=[anyof(winners)]
        g.out+=[anyof(t for k,t in enumerate(winners) if k>>j&1) for j in range((n-2).bit_length())]
        g.out+=[anyof(r.sample(winners,r.randrange(1,n))) for _ in range(3)]
    elif kind==2:
        # Adjacent and overlapping address windows with non-binary bases.
        def ge(q):
            hit=1
            for k,v in enumerate(vals):hit=(g.AND if q>>k&1 else g.OR)(hit,v)
            return hit
        limits=sorted(r.sample(range(1,(1<<n)-1),n+1))
        g.out=[g.AND(ge(x),ge(y)^1) for x,y in zip(limits,limits[1:])]
        g.out+=[g.AND(ge(x),ge(y)^1) for x,y in zip(limits[::2],limits[2::2])]
    else:
        # Speculative forwarding and squash decisions. Two lanes
        # independently compute a source match and resolve precedence.
        enable,flush,*bits=vals
        flags=[]
        for _ in range(4):
            y=r.sample(bits,len(bits))
            need=conjunction(g.XOR(x,v^r.randrange(2)) for x,v in zip(bits,y) if x!=v)
            flags.append(g.AND(need,enable))
        a,b,c,d=flags
        g.out=[g.AND(x,flush^1) for x in [a,g.AND(b,a^1),c,g.AND(d,c^1),g.OR(a,c),
                                          g.OR(b,d),anyof(flags)]]
    # Only the experiment generator removes duplicate and trivial outputs.
    # Always include the two-lane double enable if the random matching
    # network collapses to one flag. Never modify an external interface.
    from latent_nodes import axes
    mask,labels=axes(n)
    drives={0,mask,*labels}
    keep=[]
    for k,v in zip(g.out,eval_all(g),strict=True):
        if v not in drives:
            keep.append(k)
            drives.add(v)
    if len(keep)<2:
        keep.extend([g.AND(pins[0],pins[1]),g.OR(pins[-1],pins[-2])])
    g.out=keep
    return g.prune()


def case(a,i):
    if a.cores:
        name=['extra15_reciprocal_rom','extra18_fpnew_rounding'][i]
        src=(a.cores/(name+'.v')).read_bytes()
        top,mod=module(src)
        require(supports(mod),'control shape')
        clean,_=defaults(top,mod)
        g=Compiler(clean).run()
        return g,name,sha(src)
    g=build(i)
    return g,['opcode','grant','range','forward'][i%4],sha(g.binary())


def artifact(row):
    return zlib.compress(raw(row),6)


def entry(g,name,h,items,note,cache):
    origin=sha(g.binary())
    graphs={origin:g}
    for alt,rec in items:
        require(eval_all(alt)==eval_all(g),'changed control function')
        graphs[rec['candidate']]=alt
    t=cpu()
    try:actual=outcome(graphs,cache)
    except KeyError:
        actual={}
        for k,v in graphs.items():
            try:actual.update(outcome({k:v},cache))
            except KeyError:actual[k]=dict(error='unmapped primitive')
    require(all(k in actual for k in graphs),'measurement')
    return dict(parent=h,family=name,source=origin,initial=g.score(),candidates=[r for _,r in items],
            note=note,table=actual,mapper=cpu()-t)


def cache(path,prior):
    db=db_open(path)
    config=json.loads(db.execute('select config from header').fetchone()[0])
    require(config['mapper']==prior,'different mapper')
    result={}
    for x, in db.execute('select item from attempts'):
        row=json.loads(zlib.decompress(x))
        result.update({k:r for k,r in row['table'].items() if 'area' in r})
    db.close()
    return result


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.cores:a.end=2
    prior=stamp()
    saved={}
    for f in a.reuse_map:saved.update(cache(f,prior))
    t0=cpu()
    with solver(a) as (header,solve):
        cfg=dict(writer=a.writer,program=code(),mapper=prior,source='cores' if a.cores else 'constructed',
                 questions=a.questions,limit=a.limit,beam=a.beam,latent=a.latent,
                 strong=a.strong,engine=header.get('cfg',{}),seed=a.seed,batch=a.batch)
        db=db_open(a.out,cfg)
        print(sha(raw(cfg)),a.writer,len(saved),flush=True)
        known={i for i, in db.execute('select idx from attempts')}
        z=Counter()
        for j in range(a.start,a.end,a.batch):
            indexes=[i for i in range(j,min(a.end,j+a.batch)) if i not in known]
            if not indexes:continue
            cases=[case(a,i) for i in indexes]
            t=cpu()
            groups=[initialize(g,a.strong) for g,name,h in cases]
            reports=batch(groups,solve,a.questions,a.latent)
            decoded=[rebuild(pool,s) for pool,s in zip(groups,reports,strict=True)]
            elapsed=cpu()-t
            for i,(g,name,h),s,items in zip(indexes,cases,reports,decoded,strict=True):
                s.update(batch_cpu=elapsed,shared_among=len(groups))
                row=entry(g,name,h,items,s,saved)
                row.update(idx=i,cpu=cpu()-t0)
                with db:db.execute('insert into attempts values(?,?,?,?)',
                       (sha(raw([h,i])),'dev',i,artifact(row)))
                active=any(q['selected'].get('writer',0) for _,q in items)
                z.update(seen=1,changed=active,solutions=s.get('solutions',0),
                         fresh=s.get('fresh',0),latent=s.get('latent',0))
                if a.cores:
                    print(i,name,s['queries'],len(items),[v.get('area') for v in row['table'].values()],flush=True)
            print(j,dict(z),round(cpu()-t0,3),resource.getrusage(0).ru_maxrss,flush=True)
        db.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument('out',type=Path)
    p.add_argument('--cores',type=Path)
    p.add_argument('--reuse-map',type=Path,nargs='+',default=[])
    p.add_argument('--latent',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--strong',action=argparse.BooleanOptionalAction,default=True)
    for name,v in dict(start=0,end=120,batch=4).items():p.add_argument('--'+name,type=int,default=v)
    run(p.parse_args())
