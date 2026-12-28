"""Run sign-generating networks on word boundaries of processor RTL.

The development panel was already exposed. A graph is a proposal only.
For a usable replacement require the full-source and implementation
checks of the deployment guard, including the original reference portfolio.
"""
from compact import (members,panels,module,Compiler,combine,json,argparse,sha,raw,Path,
        time,write,cpu,stamp,audit,require,tempfile,code as input_code,law)
from polarity import (solve,load_model,Instance,Counter,library,torch,code as policy)
from treeplex import program


def code():return sha(Path(__file__).read_bytes()+(input_code()+policy()).encode())


def options(frames,limit,budget):
    used={}
    seen=Counter()
    for j,f in enumerate(frames[:budget]):
        if f.d<3:continue
        try:c=Instance(f.d,f.m,f.rows)
        except ValueError as exc:
            raise ValueError(f'table {j}') from exc
        if not c.eligible:seen['outside']+=1
        elif c.count>32:seen['large']+=1
        elif c.root.bit_count()<3 or not any(t!=c.root and c.active[t].bit_count()>=2
                                               for t in c.splits):seen['trivial']+=1
        else:
            used[j]=(f,c)
            seen['admissible']+=1
            if len(used)==limit:break
    return used,dict(seen)


def construct(g,chosen,lib):
    terms=[]
    for f,c,t in chosen:
        expr=c.materialize(program(t['trace']),lib)
        terms.append((f,expr,law(f.m,t['order'])))
    return combine(g,terms)


def proposals(g,choices,lib,role,model,k,cap,seed,orders):
    t=cpu()
    best=g.prune()
    origin=best.score()
    price=lambda r:r[0]+max(0,r[1]-origin[1])
    pool=[]
    seen=set()
    trials=[]
    for i,(f,c) in choices.items():
        x,info=solve(c,role,model,width=k,lib=lib,cap=cap,seed=seed^int(f.signature()[:8],16))
        for order in orders:
            z=combine(g,[(f,x,law(f.m,order))])
            sig=sha(z.binary())
            if sig in seen:continue
            seen.add(sig)
            trials.append(dict(info,index=i,frame=f.signature(),score=z.score(),order=order,graph=sig))
            pool.append((price(z.score()),len(trials)-1))
    selected=[]
    steps=[]
    for _,j in sorted(pool):
        a=trials[j]
        f,c=choices[a['index']]
        try:z=construct(g,selected+[(f,c,a)],lib)
        except ValueError as e:
            if str(e) in ('substitution cycle','overlapping rewrite'):continue
            raise
        if price(z.score())<price(best.score()):
            selected.append((f,c,a))
            steps.append(j)
            best=z
    return best,dict(trials=trials,selected=steps,cpu=cpu()-t,graph=sha(best.binary()),score=best.score())


def models(names,classic):
    table={k:(k,None) for k in classic}
    digests={}
    for item in names:
        k,f=item.split('=',1)
        require(k not in table,'duplicate')
        table[k]=('network',load_model(Path(f))[0])
        digests[k]=sha(Path(f).read_bytes())
    return table,digests


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lib=library()
    a.out.mkdir(parents=True,exist_ok=True)
    table,digests=models(a.model,a.classic)
    config=dict(version=code(),digests=digests,policies=list(table),steps=a.steps,limit=a.limit,
             order=a.order,budget=a.budget,mode=a.mode,field=a.field,cap=a.cap,width=a.width,
             seed=a.seed,audit=a.audit,library=stamp())
    for key,src in members(a):
        path=a.out/(key+'.json')
        row=dict(task=config,digest=sha(src),proposals={},outcomes={})
        if path.exists():
            row=json.loads(path.read_bytes())
            require(raw(config)==raw(row['task']) and row['digest']==sha(src),'configuration')
            if row.get('done'):continue
        t=cpu()
        try:
            top,m=module(src)
            comp=Compiler(m,mode=a.mode)
            ga=comp.run()
            frames,meta=panels(comp,steps=a.steps)
            choices,stats=options(frames,a.limit,a.budget)
        except (ValueError,KeyError,RecursionError) as exc:
            row.update(done=True,skip=type(exc).__name__+' '+str(exc)[:120],cpu=cpu()-t)
            print('skip',key,row['skip'],flush=True)
            write(path,row)
            continue
        row.update(original=ga.score(),stats=stats,frames={str(i):f.describe() for i,(f,c) in choices.items()})
        print(key,len(frames),stats,ga.score(),round(cpu()-t,2),flush=True)
        candidates={}
        if choices:
            for name,(role,net) in table.items():
                g,q=proposals(ga,choices,lib,role,net,a.width,a.cap,a.seed,a.order)
                if q['selected']:
                    text=g.verilog(top,m['ports'],recover=False).encode()
                    q['rtl']=sha(text)
                    candidates[q['rtl']]=text
                print(name,q['score'],q['graph'][:8],len(q['trials']),len(q['selected']),
                       round(q['cpu'],3),flush=True)
                if name in row['proposals']:
                    require(row['proposals'][name]['graph']==q['graph'],'proposal changed on resume')
                row['proposals'][name]=q
        row.update(preparation=cpu()-t)
        write(path,row)
        if a.audit:
            for sig,rtl in candidates.items():
                if sig in row['outcomes']:continue
                with tempfile.TemporaryDirectory(prefix='seam-') as tmp:
                    r=audit(Path(tmp)/'proof',src,rtl,top,canonical=True,replay=True)
                row['outcomes'][sig]=r
                print('verify',key,sig[:9],r.get('verified'),r.get('original_impl',{}).get('area'),
                      r.get('result_impl',{}).get('area'),r.get('result_impl',{}).get('slack'),
                      r.get('error',''),flush=True)
                write(path,row)
        row.update(done=True,cpu=cpu()-t)
        write(path,row)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('out',type=Path)
    for name in ('only','model'):p.add_argument('--'+name,nargs='*',default=[])
    for name in ('field','audit'):p.add_argument('--'+name,action='store_true')
    p.add_argument('--order',nargs='+',default=['auto','reverse','forward'])
    p.add_argument('--classic',nargs='*',default=['neutral','beam','geometry'])
    for k,v in dict(cap=128,width=1,steps=420,budget=96,limit=8,seed=701,lanes=1,lane=0,mode=1).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

