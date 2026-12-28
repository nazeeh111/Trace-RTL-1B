"""Intervene on each side of one internal wire, preserving every output.

An exact teacher identifies a group U for which every locally cheapest
implementation increases the best full-tree bill. Restore the cheapest
supplier of U, or the joint optimum. Give each downstream use the
corresponding optimal context. If a supplier and its consumer disagree
on phase, insert one scalar-controlled XOR adapter. Thus all four
vertices compute the *same function*, including both singletons.
"""
from context_value import (outside,instance,library,Search,load,sha,time,raw,np,Path,
                     require,argparse,zlib,json,db_open,Counter,resource,code as teacher)
from factorial import (graph,outcome,cpu,stamp,literal_cost,code as measure)
from symbols import (op,variable,scalar,basis,validate)
from factorize import pack
from seams import program,trailing
from squares import contrasts


def code():return sha(Path(__file__).read_bytes()+(teacher()+measure()).encode())


def force(dp,values,group,phase):
    """Construct a full tree attaining one exact conditional minimum."""
    u=group
    p=dict(dp.policy)
    c=dp.c
    desired=int(values[u][phase])
    z=int(dp.domains[u][phase])
    while u!=c.root:
        done=False
        for (a,b),(_,_,through) in dp.branches.items():
            if u!=a and u!=b:continue
            parent=a|b
            if parent not in values:continue
            required=(values[parent]-dp.cost[parent])[:,None,None]+through
            matches=required[:,phase,:] if u==a else required[:,:,phase]
            # As we ascend, the next consumer was originally priced with
            # the locally optimal child bill at this boundary. Excess cost
            # already locked in below u cancels in this parent choice.
            hits=np.argwhere(matches==values[u][phase])
            if not len(hits):continue
            above,other=map(int,hits[0])
            x,y=(phase,other) if u==a else (other,phase)
            p[parent,int(dp.domains[parent][above])]=a,b,int(dp.domains[a][x]),int(dp.domains[b][y])
            u,phase=parent,above
            done=True
            break
        require(done,'conditional traceback')
    trace=c.trace(p,dp.lib)
    require(sum(t['bill'] for t in trace)==desired,'cost inconsistency')
    require(any(t['group']==group and t['phase']==z for t in trace),'missing forced phase')
    return trace


def identify(c,lib):
    dp=Search(c,'exact',lib,7500000)
    best=dp.solve(save=True)
    prices=outside(dp)
    found=[]
    for u,y in prices.items():
        if u==c.root or y.min()!=best['cost']:continue
        local=dp.cost[u]
        cheap=int(np.where(local==local.min(),y,32767).argmin())
        joint=int(np.where(y==y.min(),local,32767).argmin())
        gap=int(y[cheap]-y[joint])
        if gap<=0:continue
        payment=int(local[joint]-local[cheap])
        require(payment>0,'non-strict conflict')
        found.append((-gap,payment,u,cheap,joint))
    if not found:return None
    # Largest teacher conflict, breaking ties before looking at hardware.
    loss,expense,u,cheap,joint=min(found)
    return dict(group=u,conflicts=len(found),extra=expense,recovered=-loss,
                supplier=[int(dp.cost[u][k]) for k in (cheap,joint)],
                optimum=best['cost'],local=force(dp,prices,u,cheap),joint=force(dp,prices,u,joint))


def crossed(c,lib,record,first,second):
    u=record['group']
    a=record['joint' if first else 'local']
    b=record['joint' if second else 'local']
    source=program(a)
    demand=program(b)
    px=next(r['phase'] for r in a if r['group']==u)
    py=next(r['phase'] for r in b if r['group']==u)
    mask=pack((px^py)>>i&1 for i in c.lookup)
    def visit(v,z,upper):
        if v.bit_count()==1:
            require(z==0,'input modified')
            return variable(trailing(v))
        if v==u and upper:
            require(z==py,'consumer orientation')
            e=visit(u,px,False)
            return op('xor',basis(c.m)[0],e,scalar(mask))
        x,y,left,right=(demand if upper else source)[v,z]
        t=c.truth(x,y,left,right,z)
        return lib.lower(c.columns(t),c.m,(visit(x,left,upper),visit(y,right,upper)))
    expr=visit(c.root,0,True)
    validate(expr,c.d,c.m,c.rows)
    if first==second:require(expr==c.materialize(demand,lib),'uncrossed mismatch')
    return expr,mask


ORDER=('base','supply','use','both')


def quartet(c,width,record,lib):
    group={}
    details={}
    for k,name in enumerate(ORDER):
        expr,mask=crossed(c,lib,record,bool(k&1),bool(k&2))
        g=graph(expr,c,width)
        h=sha(g.binary())
        group[h]=g
        details[name]=dict(hash=h,size=g.score(),bill=literal_cost(expr),adapter=mask)
    return details,group


def attempt(row):
    t=cpu()
    start=time.monotonic()
    lib=library()
    c=instance(row)
    label=identify(c,lib)
    result=dict(parent=row['digest'],label=label)
    if label:
        vertices,group=quartet(c,row['width'],label,lib)
        result.update(info=vertices,propose=cpu()-t)
        result['metrics']=m=outcome(group)
        cases=[m[vertices[k]['hash']] for k in ORDER]
        if all(x.get('slack',-1.)>=0. for x in cases):
            result['observed']=contrasts([x['area'] for x in cases])
    return dict(result,cpu=cpu()-t,wall=time.monotonic()-start)


def protocol(book):return dict(engine=code(),manifest=sha(raw(book)),library=stamp())


def run(a):
    book=load(a.book)
    lib=library()
    db=db_open(a.out,protocol(book))
    for section in a.fold:
        f=Counter()
        for i,row in enumerate(book['parts'][section][:a.end]):
            if i%a.lanes!=a.lane:continue
            prev=db.execute('select item from attempts where fold=? and idx=?',(section,i)).fetchone()
            if prev:
                item=json.loads(zlib.decompress(prev[0]))
                require(item['parent']==row['digest'],'parent')
            else:
                item=attempt(row)
                with db:db.execute('insert into attempts values(?,?,?,?)',
                     (row['digest'],section,i,zlib.compress(raw(item),3)))
            f.update(n=1,found=int(bool(item['label'])),cpu=item['cpu'],maps=len(item.get('metrics',{})))
            if 'observed' in item:
                m=item['observed']
                f.update(verified=1,strict=int(m['strict']),benefit=int(m['beneficial']),
                         gain=m['gain']*100,delay=int(m['delayed']))
                if m['strict']:print('interaction',section,i,m,flush=True)
            if f['n'] in (1,2,5) or f['n']%30==0:print(section,i,dict(f),flush=True)
        print('completed',section,dict(f),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--fold',choices=['train','selection'],nargs='+',default=['selection'])
    p.add_argument('--end',type=int)
    p.add_argument('--lanes',type=int,default=1)
    p.add_argument('--lane',type=int,default=0)
    run(p.parse_args())
