"""Single circuit constructive tests. Synthesis cannot influence any proposal.

Fix the prefix graph and limit each generator to one delivered map. A
classical reference enumerates admissible operand choices and prices
their gate formulas. A neural generator emits operand pointers before
seeing that chart. Joint and partial interventions separate encoding,
instruction selection and prefix effects.
"""
from generate import (torch,np,sha,raw,Path,load,restore,cpu,time,
            Mode,modes_of,library,WIRES,inputs,programs,decode,predict,assign,original,
            disjoint,require,json,random,argparse,phase_options,Counter,code as actor)
from experiments import (graph,equivalence,ORDER,schedule,base,cells,db_open,zlib,stamp,
                     resource,outcome,code as reference)
from teach import slice_cost,score
from interaction import describe,restore as load_pair,code as pair
from generate import solve_fields


def code():return sha(Path(__file__).read_bytes()+(actor()+pair()+reference()).encode())


@torch.no_grad()
def free(model,ref,w):
    vals=[q.rule for q in ref]
    a,e,loc,ix=describe(vals,w)
    bias,j=model.matrix(torch.from_numpy(a)[None],torch.from_numpy(e)[None])
    groups=[1<<i for i,k in enumerate(loc) if vals[k].transition]
    choices=solve_fields(bias[0].numpy(),j[0].numpy(),groups)
    return [sum(1<<i for i,k in enumerate(ix.tolist()) if val>>k&1) for val in choices]


def material(ref,width,bits,lib,rule,rng=None):
    modes=modes_of(ref,bits)
    if rule=='separate':
        expr=disjoint(modes,lib)
        return modes,expr,dict(bits=bits,expr=expr,wire=len(WIRES))
    if rule=='random':
        w=list(range(len(WIRES)+1))
        z=list(range(6))
        rng.shuffle(w)
        rng.shuffle(z)
        expr,q=decode(modes,lib,w,z)
        return modes,expr,dict(q,bits=bits,expr=expr)
    require(rule=='analytic','rule')
    plans,roles=programs(modes,lib)
    q=plans[0]
    expr=q.evaluate(roles,lib)
    return modes,expr,dict(bits=bits,expr=expr,wire=q.wire,order=q.order,attempts=len(plans))


def classical(vals,width,lib,method,rng):
    if method in ('separate','analytic'):return material(vals,width,0,lib,method)
    trials=phase_options([v.rule for v in vals],8,rng)
    if method=='random':return material(vals,width,rng.choice(trials),lib,method,rng)
    require(method=='sweep','role')
    cases=[]
    for mask in trials:
        m,x,q=material(vals,width,mask,lib,'analytic')
        v=slice_cost(width,m,x)
        cases.append((score(v),len(cases),m,x,q))
    _,i,m,x,q=min(cases)
    return m,x,dict(q,expanded=len(cases),search=[c[0] for c in cases])


def neural(vals,width,lib,mode,net,field):
    forced=None
    if mode=='basis':forced=[0]
    elif field is not None:forced=free(field,vals,width)[:1]
    if net is None:
        require(forced is not None,'missing sign generator')
        return material(vals,width,forced[0],lib,'analytic')
    bits,w,o=predict(net,vals,width,phases=forced)[0]
    if mode=='edge':return material(vals,width,bits,lib,'analytic')
    m=modes_of(vals,bits)
    x,q=decode(m,lib,w,o)
    return m,x,dict(q,bits=bits,expr=x)


def actors(a):
    table={name:(name,None,None) for name in a.classic}
    names={k:dict(mode=k) for k in a.classic}
    cache={}
    for spec in a.net:
        name,action,filename,field=(spec.split('=',3)+['',''])[:4]
        require(name.isidentifier() and name not in table and action in
                ('full','edge','basis'),'invalid role')
        for k,fun in [(filename,restore),(field,load_pair)]:
            if k and k not in cache:cache[k]=fun(Path(k))[0]
        net,other=cache.get(filename),cache.get(field)
        require(net or other,'missing model')
        table[name]=action,net,other
        names[name]=dict(mode=action,weights=[sha(Path(k).read_bytes()) if k else None
                                              for k in (filename,field)])
    return table,names


def attempt(r,table,a,lib):
    t0=cpu()
    start=time.monotonic()
    values=original(r)
    ref=assign(values,0)
    w=r['width']
    tree=base(w-1,a.tree)
    pool={}
    rng=random.Random(r['digest'])
    policy=cells(tree,a.form,rng)
    decisions={}
    for name,(method,net,field) in table.items():
        t=cpu()
        if net or field:m,x,q=neural(ref,w,lib,method,net,field)
        else:m,x,q=classical(ref,w,lib,method,random.Random(r['digest']))
        g=graph(w,m,x,tree,policy)
        h=sha(g.binary())
        pool[h]=g
        decisions[name]=dict(q,graph=h,size=g.score(),cost=score(slice_cost(w,m,x)),total=cpu()-t)
    rec=dict(parent=r['digest'],decisions=decisions,candidates=len(pool),proposal=cpu()-t0,
              sealed=sha(raw({k:q['graph'] for k,q in decisions.items()})))
    rec.update(proof=equivalence(r,pool))
    if a.measure:
        t=cpu()
        rec.update(metrics=outcome(pool))
        rec.update(verification=cpu()-t)
    return dict(rec,cpu=cpu()-t0,wall=time.monotonic()-start)


def execute(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    book=load(a.book)
    lib=library()
    table,names=actors(a)
    cfg=dict(engine=code(),book=sha(raw(book)),models=names,flow=stamp(),
             measure=a.measure,tree=a.tree,form=a.form,fold=a.fold)
    db=db_open(a.out,cfg)
    print('actors',sha(raw(cfg)),list(table),flush=True)
    totals=Counter()
    results={name:Counter() for name in table}
    for i,r in enumerate(book['parts'][a.fold][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        old=db.execute('select item from attempts where fold=? and idx=?',(a.fold,i)).fetchone()
        if old:
            rec=json.loads(zlib.decompress(old[0]))
            require(r['digest']==rec['parent'],'different parent')
        else:
            rec=attempt(r,table,a,lib)
            with db:db.execute('insert into attempts values(?,?,?,?)',
                         (r['digest'],a.fold,i,zlib.compress(raw(rec),3)))
        for name,q in rec['decisions'].items():
            m=rec.get('metrics',{}).get(q['graph'],{})
            area=m.get('area',0.) if m.get('slack',-1)>=0 else 0.
            results[name].update(aig=q['size'][0],cost=q['cost'],cpu=q['total'],clean=int(area>0),area=area,
                                 requests=q.get('attempts',1))
        totals.update(n=1,graphs=rec['candidates'],cpu=rec['cpu'],wall=rec['wall'],
                      verification=rec.get('verification',0),
                      error=sum('error' in v for v in rec.get('metrics',{}).values()))
        if totals['n'] in (1,2,5) or totals['n']%25==0:print(i,dict(totals),flush=True)
    print('total',dict(totals),resource.getrusage(0).ru_maxrss)
    for k,v in results.items():print(k,dict(v))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--fold',choices=['selection','train'],default='selection')
    p.add_argument('--classic',nargs='*',default=['analytic','separate','random','sweep'])
    p.add_argument('--net',nargs='*',default=[])
    p.add_argument('--tree',choices=['linear','bk','sk','ks'],default='bk')
    p.add_argument('--form',choices=['mux','mixed','prefix','groups','generate'],default='mux')
    p.add_argument('--measure',action='store_true')
    for k,v in dict(start=0,end=64,lane=0,lanes=1).items():p.add_argument('--'+k,type=int,default=v)
    execute(p.parse_args())
