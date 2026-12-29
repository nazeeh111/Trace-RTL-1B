"""Randomized interventions on which arithmetic wires carry a permutation.

Independently prove every proposal against the instruction truth tables.
Preserve refusals and failure labels. Take only a fixed prefix of the
training bank. Hold controls, library and endpoints fixed across arms.
"""
from splice_bus import (Operator,schedule_op,specification,Assembly,methods,Network,cpu,time,
                   sha,raw,Counter,require,library,np,json,random,read,db_open,fetch,zlib,
                   outcome,stamp,resource,Path,argparse,code as compiler)
from cpu_lane import grids
import gc,math


def code():return sha(Path(__file__).read_bytes()+(compiler()).encode()+
    Path(__file__).with_name('cpu_lane.py').read_bytes())


def circuit(row,lib):
    d=schedule_op(row)
    r=random.Random('slices.1/'+row['digest'])
    method=r.choice(('static','k2','k2','k0','catalogue'))
    tree=r.choice(('bk','bk','bk','sk'))
    parallel=Assembly.synth(d,lib,method,False,tree)
    flow=Assembly.synth(d,lib,method,True,tree)
    return d,method,tree,parallel,flow


def schedules(t,k,r):
    fixed=dict(grids(t,k))
    yield from fixed.items()
    if t>2:
        j=r.randrange(1,t-1)
        yield 'plateau',(j,)*k
    yield 'random',tuple(sorted(r.randrange(t) for _ in range(k)))
    # A pair of adjacent planes may need to move together to change
    # the critical path. Preserve both singletons and the joint change.
    if t<3:return
    y=r.randint(1,t-2)
    x=r.randrange(y)
    z=r.randrange(y+1,t)
    i=r.randint(1,k-2)
    # Distinct neighboring exponents. The first modification advances a
    # plane to the left. The other defers the following one to the right.
    v=(x,)*i+(y,y)+(z,)*(k-i-2)
    b=r.randrange(x,y)
    c=r.randint(y+1,z)
    for j in range(4):
        yield 'pair'+str(j),v[:i]+(b if j&1 else y,c if j&2 else y)+v[i+2:]


def interventions(row,d,parallel,flow,limit):
    r=random.Random('shift.4/'+row['digest'])
    width=d.k
    table=dict(methods(width))
    standard=['reverse0','rotate1.'+str((width+1)//2)]
    third=r.choice([k for k in table if k not in standard])
    for name in standard:yield name,'parallel',table[name],parallel,()
    main=r.choice(standard)
    cases=[]
    for name in [main,*[k for k in standard if k!=main],third]:
        net=table[name]
        grid=list(schedules(len(flow.sites),net.depth(),r))
        if name==main:cases.append(grid)
        else:
            keep=['in','out','inside','stairs','random']
            r.shuffle(keep)
            cases.append([x for key in keep for x in grid if x[0]==key])
    names=[main,*[k for k in standard if k!=main],third]
    for i,row_ in enumerate(cases):
        use=row_ if not i else row_[:limit]
        for tag,order in use:
            yield names[i],tag,table[names[i]],flow,order


def assemble(row,a,lib):
    t=cpu()
    d,method,tree,parallel,flow=circuit(row,lib)
    schedule=list(interventions(row,d,parallel,flow,a.extra))
    groups={}
    actions={}
    for name,tag,net,assembly,order in schedule:
        g=assembly.graph(net,order)
        h=sha(g.binary())
        groups[h]=g
        actions[name+'/'+tag]=dict(graph=h,order=order,score=g.score())
    prepared=cpu()-t
    u,spec=specification(d)
    verified={}
    for h,g in groups.items():
        try:verified[h]=(u.load(g)==spec)
        except (ValueError,ArithmeticError):verified[h]=False
    checks=cpu()-t-prepared
    seal=sha(raw([d.w,method,tree,parallel.identity,flow.identity,flow.sites,actions]))
    detail=dict(method=method,tree=tree,cores=[parallel.core.score(),flow.core.score()],
             identities=[parallel.identity,flow.identity],width=d.w,valid=verified,
             sites=len(flow.sites),programs=actions,seal=seal,prepare=prepared,verify=checks,nodes=len(u.nodes))
    return {h:g for h,g in groups.items() if verified[h]},detail


def single(row,a,lib):
    t=cpu()
    wall=time.monotonic()
    pool,detail=assemble(row,a,lib)
    gc.collect()
    metrics=outcome(pool) if a.map else {}
    return dict(parent=row['digest'],detail=detail,metrics=metrics,cpu=cpu()-t,
                wall=time.monotonic()-wall,peak=resource.getrusage(0).ru_maxrss)


def observe(v,z):
    q=v['detail']
    z.update(dict(n=1,programs=len(q['programs']),unique=len(q['valid']),bad=sum(not x for x in q['valid'].values()),
                  mapped=len(v['metrics']),cpu=v['cpu'],proof=q['verify']))
    if not v['metrics']:return
    perf={}
    for key,r in q['programs'].items():
        h=r['graph']
        m=v['metrics'].get(h)
        if m and m.get('area') and m['slack']>=0:perf[key]=m['area']
    z.update(dict(late=sum(m.get('slack',0)<0 for m in v['metrics'].values()),
                 failures=sum('area' not in m for m in v['metrics'].values())))
    classic=[v for k,v in perf.items() if k.endswith('/parallel')]
    fused={k:v for k,v in perf.items() if not k.endswith('/parallel')}
    if classic and fused:
        best=min(fused,key=fused.get)
        diff=100*(1-fused[best]/min(classic))
        z['paired']+=1
        z['positive']+=max(0.,diff)
        z['signed']+=diff
        if diff>0:z['win.'+best.split('/')[1]]+=1


def run(a):
    bank=read(a.book)
    lib=library()
    options=dict(engine=code(),protocol=stamp() if a.map else None,data=sha(raw(bank)),extra=a.extra)
    print(sha(raw(options)),flush=True)
    d=db_open(a.out,options)
    z=Counter()
    for i in range(a.start,a.end,a.stride):
        row=bank['parts']['train'][i]
        key=(row['digest'],'train',i)
        v=fetch(d,key)
        if not v:
            v=single(row,a,lib)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        require(v['parent']==key[0],'parent changed')
        observe(v,z)
        if z['n']<=2 or z['n']%8==0:
            print(i,{k:round(v,3) for k,v in z.items()},v['peak'],flush=True)
    print('final',{k:round(v,4) for k,v in z.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--map',action='store_true')
    for k,v in dict(start=0,end=256,stride=1,extra=2).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

