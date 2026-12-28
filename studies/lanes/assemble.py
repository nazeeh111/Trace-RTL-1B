"""Combine lane programs and independent upstream rewrites in one AIG."""
from factorize import (Solver,Frame,time,sha,raw,Path,validate,require,summary,
                       PRICES,code as grammar)
from symbols import implement,Graph
from frames import (source,module,Compiler,panels,ancestors,argparse,tempfile,json,HERE,sys)
from wordcuts import insert
from interventions import cpu,outcome,stamp
from audit import write,audit


def code():return sha(Path(__file__).read_bytes()+grammar().encode())


def combine(g,terms,upstream=()):
    """Use a fresh DAG and resolve dependencies, refusing overlapping roots."""
    out=Graph(g.n)
    done={i:i*2 for i in range(g.n+1)}
    pending={}
    active=set()
    for cut,new in upstream:
        mapping=insert(out,new,[2*k for k in cut.pins])
        for root,v in zip(cut.roots,mapping,strict=True):
            require(root>>1 not in done,'overlapping boundary')
            done[root>>1]=v^(root&1)
    for j,(f,expr,order) in enumerate(terms):
        validate(expr,f.d,f.m,f.rows)
        for root in f.roots:
            require(root>>1 not in done and root>>1 not in pending,'overlapping rewrite')
            pending[root>>1]=j
    def resolve(x):
        k=x>>1
        if k not in done:
            if k in pending:
                idx=pending[k]
                require(idx not in active,'substitution cycle')
                active.add(idx)
                f,expr,order=terms[idx]
                scalar=[resolve(2*i) for i in f.globals]
                words=[[resolve(p) for p in w] for w in f.words]
                signals=implement(out,expr,scalar,words,order)
                for root,v in zip(f.roots,signals,strict=True):done[root>>1]=v^(root&1)
                active.remove(idx)
            else:
                a,b=g.gates[k]
                done[k]=out.AND(resolve(a),resolve(b))
        return done[k]^(x&1)
    out.out=[resolve(p) for p in g.out]
    return out.prune()


def law(rank,order):
    if order=='forward':return tuple(range(rank))
    if order=='reverse':return tuple(reversed(range(rank)))
    if order=='auto':return ()
    raise ValueError('control order')


def single(comp,frame,method='decompose',order='auto',delay=0.):
    t=cpu()
    s=Solver(frame.d,frame.m,classical=method=='decompose',delay=delay)
    expr,notes=s.synthesize(frame.rows)
    key=law(frame.m,order)
    g=combine(comp.g,[(frame,expr,key)])
    return g,dict(notes,expr=expr,cost=cpu()-t,frame=frame.describe(),order=key,
                  size=g.score(),hash=sha(g.binary()))


def scans(a):
    for case in a.only:
        src=source(a.inputs,case)
        top,m=module(src)
        comp=Compiler(m,a.mode)
        try:origin=comp.run()
        except ValueError as e:
            print(case,'skipped',str(e),flush=True)
            continue
        frames,status=panels(comp)
        print(case,origin.score(),status,flush=True)
        for index,f in enumerate(frames[:a.top]):
            for method in a.method:
                try:g,q=single(comp,f,method)
                except ValueError as exc:
                    if str(exc)!='search limit':raise
                    print(index,'budget')
                    continue
                print(method,index,f.d,f.m,f.saved,g.score(),q['area'],q['trials'],
                      round(q['cost'],3),q['hash'][:7],flush=True)
                if index<a.verbose:print(q['expr'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--method',nargs='+',default=['shannon','decompose'])
    p.add_argument('--mode',type=int,default=1)
    p.add_argument('--top',type=int,default=4)
    p.add_argument('--verbose',type=int,default=1)
    scans(p.parse_args())
