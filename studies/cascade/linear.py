"""Independent linear and integer controls for a fixed cut chart.

There is at most one production at a reached node. For a given parent,
sum the mass of all its mutually exclusive productions requesting child
j and impose this as one lower bound on the child's activation. Different
parents can reuse one realization. This models sharing exactly for binary
solutions. Neither model optimizes routing or mapped area.
"""
import time
from recourse import ints,np,require,inflate,Path
from encode import verify,connect,load,spec,unpack,raw,Counter
import highspy as highs
import argparse,math


def optimum(f,initial,integral=True,max_nodes=500,seconds=30.):
    started=time.process_time()
    s=highs.Highs()
    def ok(x):require(x!=highs.HighsStatus.kError,'HiGHS failed')
    for k,v in dict(threads=1,parallel='off',output_flag=False,random_seed=873,
                    mip_rel_gap=1.e-10,mip_abs_gap=1.e-10,presolve='on',mip_max_nodes=max_nodes,
                    time_limit=seconds).items():ok(s.setOptionValue(k,v))
    m,n=f.m,f.n
    c=f.local.astype(np.float64)
    ok(s.addCols(m,c,np.zeros(m),np.ones(m),0,[],[],[]))
    index=[];values=[];lo=[];hi=[];start=[]
    def constraint(i,opp,lb,ub):
        start.append(len(index))
        lo.append(lb);hi.append(ub)
        k=int(f.cols[i+1]-f.cols[i])
        index.extend(range(f.cols[i],f.cols[i+1]))
        index.extend(opp)
        values.extend([1.]*k+[-1.]*len(opp))
    for i in range(n):
        constraint(i,[],float(f.out[i]),1.)
        targets={}
        for a in range(f.cols[i],f.cols[i+1]):
            for j in f.dep[f.rows[a]:f.rows[a+1]]:targets.setdefault(j,[]).append(a)
        for j,actions in targets.items():constraint(j,actions,0.,1.)
    ok(s.addRows(len(lo),np.array(lo),np.array(hi),len(index),ints(start),ints(index),np.array(values)))
    if integral:
        ids=np.arange(f.m,dtype=np.int32)
        ok(s.changeColsIntegrality(m,ids,np.ones(m,np.uint8)))
        unit=np.zeros(m)
        unit[initial]=1.
        _,active,_=f.demand(unit)
        unit[initial]=active
        ok(s.setSolution(m,ids,unit))
    ok(s.run())
    info=s.getInfo()
    status=s.getModelStatus()
    solution=s.getSolution()
    record=dict(integer=integral,optimal=False,status=s.modelStatusToString(status),
                nodes=info.mip_node_count,iterations=info.simplex_iteration_count,
                version=s.version(),cpu=time.process_time()-started)
    if not solution.value_valid or status!=highs.HighsModelStatus.kOptimal:return None,record
    x=np.asarray(solution.col_value)
    require(np.min(x)>-1e-6 and np.max(x)<1.000001,'out of range')
    is_binary=np.max(np.abs(x-np.rint(x)))<1e-5
    price=float(x@c)
    if integral:require(is_binary,'fractional')
    decision=initial.copy()
    for i in range(n):
        z=x[f.cols[i]:f.cols[i+1]]
        if z.max()>1.e-6:decision[i]=f.cols[i]+int(z.argmax())
    incumbent=np.zeros(m)
    incumbent[decision]=1.
    measured=f.demand(incumbent)[0]
    require(measured>=price-1.e-4 and (not is_binary or abs(measured-price)<1.e-4),'bad bound')
    return decision,dict(record,optimal=True,binary=bool(is_binary),objective=price,rounded=measured)


def test(a):
    book=load(a.book)
    db=connect(a.data)
    verify(db,spec(book))
    totals=Counter()
    for j,digest,blob in db.execute("select idx,parent,arrays from sample where fold=? and idx<? order by idx",
            ('selection',a.limit)):
        require(digest==book['parts']['selection'][j]['digest'],'corpus')
        if not blob:continue
        entry=unpack(blob)
        f=inflate(entry)
        initial=entry['last0']
        prob=np.zeros(f.m)
        prob[initial]=1.
        base=f.demand(prob)[0]
        _,lp=optimum(f,initial,False)
        _,integer=optimum(f,initial,True)
        totals.update(n=1,cpu=lp['cpu']+integer['cpu'])
        if lp['optimal'] and integer['optimal']:
            require(lp['objective']<=integer['objective']+.001 and integer['objective']<=base+.001,'objective')
            totals.update(exact=1,base=base,bound=lp['objective'],optimal=integer['rounded'],
                          gap=base>integer['rounded'],eps=abs(lp['objective']-integer['rounded'])>.001)
        if j%20==0:print(j,dict(totals),flush=True)
    print('result',dict(totals))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('--limit',type=int,default=138)
    test(p.parse_args())

