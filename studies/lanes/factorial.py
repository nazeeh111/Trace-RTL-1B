"""Measure mode-polarity interventions under independent ABC+STA feedback."""
from exhaust import (reconstruct,instance,Instance,library,Search,program,code as exhaustive,
                     get,connect,load,db_open,Path,time,json,zlib,sha,raw,
                     Counter,require,resource,argparse,unpack)
from symbols import implement,Graph,basis
from factorize import literal_cost
from frames import column
from interventions import outcome,cpu,stamp
import random


def code():return sha(Path(__file__).read_bytes()+exhaustive().encode())


def graph(expr,c,w,order=()):
    """Contiguous buses after the global pins. Verify each complete lane."""
    d,m=c.d,c.m
    g=Graph(m+d*w)
    controls=[2*(i+1) for i in range(m)]
    locals_=[[2*(m+i*w+j+1) for j in range(w)] for i in range(d)]
    g.out=implement(g,expr,controls,locals_,order)
    g=g.prune()
    require(g.n==m+d*w and len(g.out)==w,'boundary width')
    full,signals=basis(m+d)
    expected=sum(t<<(i<<d) for i,t in enumerate(c.target))
    shared={k>>1:signals[d+i] for i,k in enumerate(controls)}
    for j,v in enumerate(g.out):
        atoms={k[j]>>1:signals[i] for i,k in enumerate(locals_)}
        require(column(g,v,{**atoms,**shared},full)==expected,'wrong data response')
    return g


def transform(trace,patch):
    # Replace complete edge variables in an immutable tree. Do not
    # perturb a consumer and leave its supplying phase stale.
    old={v['group']:v['phase'] for v in trace}
    require(set(patch)<=set(old),'noninternal wire')
    new={**old,**patch}
    return {(u,new[u]):(a,b,new.get(a,0),new.get(b,0))
           for v in trace for u,a,b in [(v['group'],v['left'],v['right'])]}


def interventions(c,data,lib,rng):
    programs={k:program(data[k]['trace']) for k in ('exact','neutral','local')}
    trace=data['exact']['trace']
    group=[v['group'] for v in trace[1:] if v['phase']]
    rng.shuffle(group)
    programs['zero']=transform(trace,{v['group']:0 for v in trace[1:]})
    # Zero two signs from the optimal configuration, preserving all
    # other sends. The treatment restores the original sign at each.
    if len(group)>=2:
        a,b=group[:2]
        for k,patch in [('base',{a:0,b:0}),('left',{b:0}),('right',{a:0}),('both',{})]:
            programs[k]=transform(trace,patch)
    else:
        # Reverse direction for a separate randomized control group.
        changes=[]
        for v in trace[1:]:
            key=v['group']
            mask=c.active[key]
            choices=[i for i in range(c.count) if (mask&(mask-1))>>i&1]
            if choices:changes.append((key,v['phase']^(1<<rng.choice(choices))))
        if len(changes)>=2:
            rng.shuffle(changes)
            for k,ids in [('draw',[]),('draw1',[0]),('draw2',[1]),('draw12',[0,1])]:
                programs[k]=transform(trace,dict(changes[i] for i in ids))
    return programs


def render(c,paths,width,lib,orders=None):
    proposals={}
    group={}
    for k,prog in paths.items():
        expr=c.materialize(prog,lib)
        order=(orders or {}).get(k,())
        g=graph(expr,c,width,order)
        h=sha(g.binary())
        trail=c.trace(prog,lib)
        group[h]=g
        proposals[k]=dict(trace=trail,structural=sum(z['bill'] for z in trail),
                     formula=literal_cost(expr),cost=g.score(),hash=h,order=order)
    return group,proposals


def attempt(row,data):
    ti=cpu()
    start=time.monotonic()
    rng=random.Random(row['digest'])
    lib=library()
    c=instance(row)
    paths=interventions(c,data,lib,rng)
    group,proposed=render(c,paths,row['width'],lib)
    t0=cpu()
    record=outcome(group)
    return dict(parent=row['digest'],proposals=proposed,metrics=record,construction=t0-ti,
                cpu=cpu()-ti,wall=time.monotonic()-start)


def settings(book):
    return dict(version=code(),manifest=sha(raw(book)),library=stamp())


def measure(a):
    book=load(a.book)
    lib=library()
    src=connect(book,a.labels)
    db=db_open(a.out,settings(book))
    for fold in a.fold:
        size=Counter()
        for i,row in enumerate(book['parts'][fold][:a.end]):
            if i%a.lanes!=a.lane:continue
            pair=(fold,i)
            old=db.execute('select item from attempts where fold=? and idx=?',pair).fetchone()
            if old:
                rec=unpack(old[0])
                require(rec['parent']==row['digest'],'parent mismatch')
            else:
                data=get(src,fold,i,row)
                require(data is not None,'missing costs')
                rec=attempt(row,data)
                with db:db.execute('insert into attempts values(?,?,?,?)',
                           (row['digest'],*pair,zlib.compress(raw(rec),3)))
            size.update(n=1,maps=len(rec['metrics']),cpu=rec['cpu'],wall=rec['wall'],
                        errors=sum('error' in z for z in rec['metrics'].values()))
            summary={}
            for k,y in rec['proposals'].items():
                v=rec['metrics'][y['hash']]
                if v.get('slack',-1)>=0:summary[k]=v['area']
            if all(k in summary for k in ('neutral','exact','local')):
                size.update(common=1,gain=100*(1.-summary['exact']/summary['neutral']),
                            win=int(summary['exact']<summary['neutral']),loss=int(summary['exact']>summary['neutral']))
            if size['n'] in (1,2) or size['n']%20==0:print(fold,i,dict(size),flush=True)
        print('finished',fold,dict(size),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','labels','out'):p.add_argument(k,type=Path)
    p.add_argument('--fold',nargs='+',choices=['train','selection'],default=['train'])
    p.add_argument('--end',type=int,default=768)
    p.add_argument('--lanes',type=int,default=1)
    p.add_argument('--lane',type=int,default=0)
    measure(p.parse_args())
