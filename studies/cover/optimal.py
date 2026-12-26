"""HiGHS oracle for the signed cover grammar, with a separate primal replay.

One production per live vertex. For every possible user sum the demands
that are mutually exclusive. A single optional inverter can supply the
other phase but may not stand in for the defining cell.
"""
from actions import Network,examples,INV,check,cpu,np,sys,itertools,collections
import math
import highspy as h

def solve(a,integer=True,*,limit=120.,nodes=2048,incumbent=None,strengthen=True):
    start=cpu()
    s=h.Highs()
    def ok(r):check(r!=h.HighsStatus.kError,'solver')
    for k,v in dict(threads=1,parallel='off',output_flag=False,random_seed=967,
                    time_limit=limit,mip_rel_gap=1.e-9,mip_max_nodes=nodes).items():
        ok(s.setOptionValue(k,v))
    index=np.cumsum([0]+[len(x) for x in a.choices]).tolist()
    n=index[-1]+a.n-1
    def inverter(i):return index[-1]+i-1
    price=np.array([q.area for row in a.choices for q in row]+[INV]*(a.n-1),dtype=float)
    ok(s.addCols(n,price,np.zeros(n),np.ones(n),0,[],[],[]))
    cols=[];values=[];lower=[];upper=[];offset=[]
    def row(pos,neg=(),lo=0.,hi=h.kHighsInf):
        offset.append(len(cols));lower.append(lo);upper.append(hi)
        cols.extend(pos);cols.extend(neg)
        values.extend([1.]*len(pos));values.extend([-1.]*len(neg))
    roots=set(a.roots)
    for i in range(1,a.n):
        selfids=list(range(index[i],index[i+1]))
        row(selfids,[inverter(i)])
        row(selfids,lo=float((2*i in roots) or (2*i+1 in roots)),hi=1.)
        for bit in [0,1]:
            if 2*i+bit in roots:
                row([j for j in selfids if a.choices[i][j-index[i]].phase==bit]+[inverter(i)],lo=1.)
        # Group each distinct demand by its consumer. Constants are free.
        groups=collections.defaultdict(list)
        for k,m in enumerate(a.choices[i],index[i]):
            for p in set(m.pins):
                if p>=2:groups[p].append(k)
        for j in sorted({p>>1 for p in groups}):
            pos,neg=groups[2*j],groups[2*j+1]
            producers=list(range(index[j],index[j+1]))
            row(producers,sorted(set(pos+neg)))
            for bit,required in enumerate([pos,neg]):
                justified=[k for k in producers if a.choices[j][k-index[j]].phase==bit]
                if required and len(justified)<len(producers):
                    row(justified+[inverter(j)],required)
    if strengthen:
        # Every reachable AND lies inside at least one selected segment.
        # A root is realized. Following a path to an input either stays
        # inside its current segment or makes the boundary node live.
        from collections import defaultdict
        cover=defaultdict(list)
        for i in range(a.g.n+1,a.n):
            for k,m in enumerate(a.choices[i],index[i]):
                edge={p>>1 for p in m.pins}
                inside=set()
                todo=[i]
                while todo:
                    t=todo.pop()
                    if t in edge or t in inside or not t:continue
                    check(t>a.g.n,'nonstructural cut')
                    inside.add(t)
                    todo.extend(x>>1 for x in a.g.gates[t])
                for t in inside:cover[t].append(k)
        needed=set(v>>1 for v in a.roots)
        for i in range(a.n-1,a.g.n,-1):
            if i in needed:
                row(cover[i],lo=1.)
                needed.update(p>>1 for p in a.g.gates[i])
    ok(s.addRows(len(offset),np.array(lower),np.array(upper),len(cols),
                 np.array(offset,np.int32),np.array(cols,np.int32),np.array(values)))
    if integer:
        ids=np.arange(n,dtype=np.int32)
        ok(s.changeColsIntegrality(n,ids,np.ones(n,np.uint8)))
        select=a.seed if incumbent is None else incumbent
        total,refs=a.walk(select)
        point=np.zeros(n)
        for i in range(1,a.n):
            if refs[i*2]+refs[i*2+1]:
                point[index[i]+select[i]]=1.
                point[inverter(i)]=bool(refs[2*i+1-a.choices[i][select[i]].phase])
        check(abs(point@price-total)<1.e-6,'incorrect start')
        ok(s.setSolution(n,ids,point))
    ok(s.run())
    status=s.getModelStatus()
    sol=s.getSolution()
    stats=s.getInfo()
    result=dict(status=s.modelStatusToString(status),solver=s.version(),integer=integer,
                columns=n,rows=len(offset),nnz=len(cols),simplex=int(stats.simplex_iteration_count),
                nodes=int(stats.mip_node_count),cpu=cpu()-start,optimal=False)
    if status!=h.HighsModelStatus.kOptimal or not sol.value_valid:return None,result
    weights=np.asarray(sol.col_value)
    check(np.min(weights)>-1.e-5 and np.max(weights)<1.00001,'bad primal')
    value=float(weights@price)
    integral=bool(np.max(abs(weights-np.rint(weights)))<1.e-5)
    check(integral or not integer,'fractional decision')
    option=[0]+[int(np.argmax(weights[index[i]:index[i+1]])) for i in range(1,a.n)]
    actual,refs=a.walk(option)
    if integral:check(abs(actual-value)<1.e-5,'integer cover does not replay')
    result.update(optimal=True,integral=integral,objective=value,rounded=actual)
    return (option,weights[:index[-1]].astype(np.float32),weights[index[-1]:].astype(np.float32)),result

def exhaustive(a,limit=300000):
    count=math.prod(len(x) for x in a.choices[1:])
    check(count<=limit,'exhaustive limit')
    return min(a.walk([0,*p])[0] for p in itertools.product(*(range(len(x)) for x in a.choices[1:])))

if __name__=='__main__':
    for key,kind,_,net in itertools.islice(examples(sys.argv[1],'train'),int(sys.argv[2])):
        a=Network(net)
        _,lp=solve(a,False)
        info=[*key,kind,a.n,a.source,a.walk(a.seed)[0],round(lp.get('objective',-1),2),lp.get('rounded'),round(lp['cpu'],3)]
        if a.n<=int(sys.argv[3]):
            _,result=solve(a,True)
            info.extend([result['status'],result.get('rounded'),round(result['cpu'],3)])
        print(*info,flush=True)
