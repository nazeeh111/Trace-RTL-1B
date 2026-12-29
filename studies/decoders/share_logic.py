"""Extract low-cost shared implementations from a cyclic choice graph.

The objective is a bounded proxy. A legal encoding must have one
production per demanded value, every support provided, and no dependency
cycles. We add cuts for witnessed cycles. A search limit is never proof
of optimality. Reinterpret every emitted output on the full input cube.
"""
from latent_nodes import (Path,sys,sha,raw,require,Graph,eval_all,axes,random,product,
      Counter,defaultdict,code as grammar,Catalog,time,resource,json,argparse,ROOT,HERE)
import highspy as highs
import numpy as np
from states import depth,language,synthetic,solve as frontier


def code():return sha(Path(__file__).read_bytes()+grammar().encode())


def cycles(active,deps):
    complete=set()
    path=[]
    live={}
    found=[]
    def search(v):
        if v in complete:return
        if v in live:
            found.append(tuple(active[t] for t in path[live[v]:]))
            return
        require(v in active,'open dependency')
        live[v]=len(path)
        path.append(v)
        for j in deps[active[v]]:search(j)
        path.pop()
        del live[v]
        complete.add(v)
    for v in active:search(v)
    return found


def extract(pool,prior=(),xor_cost=19,node_budget=96,keep=9,monotone=True):
    started=time.process_time()
    best,costs=depth(pool,xor_cost)
    falls=pool.emit(best)
    menu=language(pool,best,costs,keep,monotone)
    vars_=[(n,v) for n in menu for v in menu[n]]
    items={p:i for i,p in enumerate(vars_)}
    deps=[]
    demand=defaultdict(list)
    bundles=defaultdict(lambda:defaultdict(list))
    for i,(n,(a,b,k)) in enumerate(vars_):
        demand[n].append(i)
        row=tuple(q for q in [pool.same(a),pool.same(b)] if q not in pool.terminals)
        deps.append(row)
        for m in row:bundles[n][m].append(i)
    fee=[xor_cost if v[-1] else 10 for _,v in vars_]
    s=highs.Highs()
    def ok(q):require(q!=highs.HighsStatus.kError,'integer model')
    n=len(vars_)
    info=dict(variables=n,monotone=monotone,rows=len(menu),acyclic=False,optimal=False,iterations=0,nodes=0,cuts=0)
    if not n or n>130:
        return *falls,dict(info,status='size',cpu=time.process_time()-started)
    for k,v in dict(threads=1,parallel='off',output_flag=False,random_seed=834,
                    mip_abs_gap=1.e-9,mip_rel_gap=1.e-9,mip_max_nodes=node_budget).items():
        ok(s.setOptionValue(k,v))
    # Break ties with a deterministic secondary sum too small to alter
    # any primary integer cost. Exhaustive optimality only if closed.
    obj=np.asarray(fee,np.float64)+np.arange(1,n+1)/((n+1)**2)
    ok(s.addCols(n,obj,np.zeros(n),np.ones(n),0,[],[],[]))
    cols=[]
    vals=[]
    starts=[]
    lo=[]
    hi=[]
    def row(pos,neg=(),low=0.,high=1.):
        starts.append(len(cols))
        lo.append(low)
        hi.append(high)
        cols.extend(pos)
        cols.extend(neg)
        vals.extend([1.]*len(pos)+[-1.]*len(neg))
    for h,v in menu.items():
        row(demand[h],low=float(h in pool.goals))
        for m,requests in bundles[h].items():row(demand[m],requests)
    # Exclude short cycles even in the LP relaxation.
    for a in list(bundles):
        for b,ids in list(bundles[a].items()):
            if b>a and b in bundles and a in bundles[b]:row(ids+bundles[b][a])
    forbidden=set()
    for before in prior:
        q=tuple(sorted(items[x] for x in before.items() if x in items))
        if len(q)==len(before) and q:
            row(q,high=float(len(q)-1))
            forbidden.add(q)
    ints=lambda x:np.asarray(x,dtype=np.int32)
    ok(s.addRows(len(starts),np.asarray(lo),np.asarray(hi),len(cols),ints(starts),ints(cols),np.array(vals)))
    ix=ints(range(n))
    ok(s.changeColsIntegrality(n,ix,np.ones(n,np.uint8)))
    if not prior:
        x=np.zeros(n)
        for k in falls[1].items():x[items[k]]=1.
        ok(s.setSolution(n,ix,x))
    for _ in range(6):
        ok(s.run())
        solution=s.getSolution()
        state=s.getModelStatus()
        report=s.getInfo()
        info.update(status=s.modelStatusToString(state),iterations=info['iterations']+1,
                    nodes=info['nodes']+max(0,int(report.mip_node_count)))
        if not solution.value_valid or report.primal_solution_status!=highs.SolutionStatus.kSolutionStatusFeasible:
            break
        select=[j for j,x in enumerate(solution.col_value) if x>.5]
        active={vars_[i][0]:i for i in select}
        require(len(active)==len(select) and set(pool.goals)<=set(active),'partial cover')
        broken=cycles(active,deps)
        if not broken:
            g,used=pool.emit({v:vars_[i][1] for v,i in active.items()})
            actual=tuple(sorted(items[t] for t in used.items()))
            require(not any(set(p)<=set(actual) for p in forbidden),'excluded cover')
            info.update(acyclic=True,optimal=state==highs.HighsModelStatus.kOptimal,
                        cost=sum(fee[j] for j in actual),cpu=time.process_time()-started)
            return g,used,info
        for q in broken:
            ok(s.addRow(0.,len(q)-1.,len(q),ints(q),np.ones(len(q))))
            info['cuts']+=1
        if info['nodes']>=node_budget:break
    return *falls,dict(info,cpu=time.process_time()-started)



def tests():
    total=Counter()
    started=time.process_time()
    for j in range(64):
        g=synthetic(j,3+j%2)
        pool=Catalog(g)
        pool.strengthen()
        pool.close()
        a,chosen,record=next(frontier(pool,width=2048,keep=3))
        b,used,independent=extract(pool,keep=3)
        total.update(graphs=1)
        if independent['optimal'] and record['complete']:
            require(record['cost']==independent['cost'],'integer optimum disagrees')
            total.update(matched=1)
        require(eval_all(g)==eval_all(a)==eval_all(b),'different graph')
        if j%8==7:print(j+1,dict(total),round(time.process_time()-started,3),flush=True)
    require(total['matched']>=20,'not enough completed solves')


if __name__=='__main__':tests()
