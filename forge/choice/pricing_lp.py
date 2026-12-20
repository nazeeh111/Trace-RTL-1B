"""Independent, continuous HiGHS benchmark for acyclic sharing.

For each child c and potential user u require the activation of c to
cover the sum of the mutually exclusive choices of u that consume c.
Inputs and root children need no such constraints. Positive prices
and a DAG make upper bounds on activations redundant at optimality.
The corresponding dual variable is the amount c may charge u. We
independently round every feasible solution into integer lower bounds.
"""
import numpy as np
from dividend import allocate,verify,UNIT

def solve(g,*,integer=False):
    import highspy as h
    s=h.Highs()
    def check(ret):
        if ret==h.HighsStatus.kError:raise ValueError('LP operation')
    for key,val in dict(threads=1,parallel='off',output_flag=False,random_seed=790,
                 time_limit=30.,mip_rel_gap=1e-8,mip_max_nodes=128).items():
        check(s.setOptionValue(key,val))
    check(s.addCols(g.m,g.price,np.zeros(g.m),np.full(g.m,1. if integer else h.kHighsInf),0,[],[],[]))
    roots=np.flatnonzero(g.roots)
    included=[[] for _ in range(g.k)]
    for i,(a,b) in enumerate(g.arcs.tolist()):
        if a>=0:included[a].append(i)
        if b>=0:included[b].append(i)
    start=[];cols=[];coefs=[]
    for j,v in enumerate(np.concatenate((g.source,roots))):
        start.append(len(cols))
        lo,hi=g.start[v:v+2]
        cols.extend(range(lo,hi))
        coefs.extend([1.]*int(hi-lo))
        if j<g.k:
            cols.extend(included[j])
            coefs.extend([-1.]*len(included[j]))
    count=len(start)
    check(s.addRows(count,np.r_[np.zeros(g.k),np.ones(len(roots))],np.full(count,h.kHighsInf),
        len(cols),np.asarray(start,np.int32),np.asarray(cols,np.int32),np.asarray(coefs)))
    if integer:
        ids=np.arange(g.m,dtype=np.int32)
        check(s.changeColsIntegrality(g.m,ids,np.ones(g.m,np.uint8)))
        _,_,live=g.actual(g.pick)
        init=np.zeros(g.m)
        init[g.pick[live]]=1.
        check(s.setSolution(g.m,ids,init))
    check(s.run())
    result=s.getSolution()
    status=s.getModelStatus()
    report=dict(solver=s.version(),status=s.modelStatusToString(status),stages=int(s.getInfo().simplex_iteration_count),
                nodes=int(s.getInfo().mip_node_count))
    if status!=h.HighsModelStatus.kOptimal or not result.value_valid:return g.pick,report
    primal=np.asarray(result.col_value)
    upper=float(primal@g.price)
    if (primal< -1.e-6).any() or not np.isfinite(primal).all():raise ArithmeticError('invalid primal')
    sel=np.array([a+np.argmax(primal[a:b]) for a,b in zip(g.start,g.start[1:])],np.int32)
    fraction=np.abs(primal-np.rint(primal))
    report.update(optimum=upper,fractional=int((fraction>1.e-6).sum()))
    if integer and (report['fractional'] or abs(upper-g.actual(sel)[0])>1.e-5):
        raise ArithmeticError('integer extraction')
    if not integer:
        if not result.dual_valid:raise ArithmeticError('invalid dual')
        dual=np.asarray(result.row_dual)
        if abs(dual[g.k:].sum()-upper)>1.e-5:raise ArithmeticError('LP gap')
        bills=np.maximum(0.,dual[:g.k])
        total=np.bincount(g.source,weights=bills,minlength=g.n)[g.source]
        ratio=bills/np.where(total>0.,total,1.)
        lower=verify(g,allocate(g,ratio))
        # The floor is valid even where the solver only achieved numerical
        # feasibility. Preserve both results and report the discrepancy.
        report.update(integer_bound=lower,rounding=upper-lower/UNIT)
        if lower>UNIT*upper+1.e-3:raise ArithmeticError('invalid rounded LP bound')
    return sel,report
