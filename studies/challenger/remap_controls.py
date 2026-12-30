"""A processor sensitivity check against all eight pinned ABC recipes.

Hold the source, chosen RTL and timing constraints fixed. Every recipe
must prove its own mapped netlist against the original source. Report
both the default and the best timing-clean result for every architecture.
The extra sweeps are diagnostics after the three-report trial.
"""
from processor_study import (Path,sha,raw,require,json,source,library,cpu,torch,argparse,
    select,best,write,code as source_code)
from cpu_receipt import subset
import sys
import tempfile
import subprocess
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'independent'))
import aiger_adapter as bridge
import audit
import exhaust
from processor_study import rtl


def code():
    return sha(Path(__file__).read_bytes()+source_code().encode()+
                Path(audit.__file__).read_bytes()+bridge.signature().encode())


def assess(src,top,text,name,method):
    require(name in ('candidate','original'),'architecture')
    start=cpu()
    with tempfile.TemporaryDirectory(prefix='diagnostic-') as path:
        d=Path(path)/'proof'
        audit.setup(d)
        (d/'spec.v').write_bytes(audit.unrestricted(src))
        (d/(name+'.v')).write_bytes(text)
        audit.aig(d,'spec',top)
        audit.aig(d,name,top)
        audit.compare(d,name)
        result=audit.implement(d,name,top,style=method,prove=True)
        require(result['cec'] and result['met']==(result['slack']>=0),'invalid map')
        return dict(subset(result,('area','slack','met','sha','cec')),cpu=cpu()-start)


def fitted(a,options,lib):
    """Test both fit-only portfolios on their original constructor panel.

    A slot in the new development panel may stand for a different program.
    Always recover the actual programs used for fitting and measure those.
    """
    params=dict(options,family='original')
    src,s,_,field=source(a.source,lib,params)
    field.explore()
    tables=exhaust.read_tables(a.fixed)
    assignments=exhaust.fixed([h for p,h in field.history],field.w,tables)
    due=sorted({h for ids in assignments.values() for h in ids})
    metrics={}
    for h,_ in field.check(due):
        text=rtl(s,field.graph[h])
        with bridge.using():values=assess(src,s.top,text,'candidate','abc')
        metrics[h]=dict(values,rtl=sha(text),program=field.plan[h])
    require(set(due)==metrics.keys(),'missing fitted observations')
    winners={k:best(metrics,ids) for k,ids in assignments.items()}
    for k,h in winners.items():print('fitted',k,h,metrics.get(h,{}).get('area'),flush=True)
    return dict(settings=params,panel=field.seal(),history=field.history,width=field.w,
                calls=metrics,choices=assignments,winners=winners)


def run(a):
    torch.set_num_threads(1)
    doc=json.loads(a.screen.read_bytes())
    receipt=json.loads(a.verified.read_bytes())
    lib=library()
    src,s,_,f=source(a.source,lib,doc['identity']['options'])
    require(doc['identity']['engine']==source_code() and doc['identity']['instrument']=='rtl'
            and receipt['source']==sha(src) and receipt['reference']=='abc' and
            all(t['verified'] and t['sat'] and t['eqy'] for t in receipt['trials']),'source proof')
    choices=['original','prior','hardware',receipt['method'],*a.also]
    require(len(set(choices))==len(choices) and all(k in receipt['methods'] for k in choices[1:]),
            'repeated or unavailable sweep control')
    config=dict(methods=audit.MAPS,code=code(),source=sha(src),trial=sha(a.verified.read_bytes()),
            arms=choices,fixed=sha(a.fixed.read_bytes()) if a.fixed else None)
    result=dict(config=config,observations={})
    if a.out.exists():
        result=json.loads(a.out.read_bytes())
        require(raw(result['config'])==raw(config),'different sweep')
    t=cpu()
    if a.fixed and 'fitted' not in result:
        result['fitted']=fitted(a,doc['identity']['options'],lib)
        write(a.out,result)
    for choice in choices:
        if choice=='original':
            text=src
            ref=receipt['trials'][0]['original_impl']
        else:
            _,subject,text,h,ref,_=select(a.source,a.screen,choice,lib)
            require(subject.top==s.top and h==receipt['methods'][choice]['winner'],'different control')
        results=result['observations'].setdefault(choice,dict(rtl=sha(text),methods={}))
        require(results['rtl']==sha(text),'chose different RTL')
        calls=results['methods']
        name='original' if choice=='original' else 'candidate'
        for method in audit.MAPS:
            if method not in calls:
                try:
                    with bridge.using():calls[method]=assess(src,s.top,text,name,method)
                except (ArithmeticError,ValueError,subprocess.TimeoutExpired) as exc:
                    calls[method]=dict(error=type(exc).__name__)
                write(a.out,result)
            v=calls[method]
            if method=='abc':
                require(all(v[k]==ref[k] for k in ('area','slack','sha')),'default remap drift')
            print(choice,method,v.get('area'),v.get('slack'),v.get('error'),round(cpu()-t,2),flush=True)
        valid={k:v['area'] for k,v in calls.items() if v.get('met') and v.get('cec')}
        results['best']=min(valid,key=valid.get) if valid else None
        write(a.out,result)
        print('best',choice,results['best'],min(valid.values(),default=None),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','screen','verified','out'):p.add_argument(name,type=Path)
    p.add_argument('--fixed',type=Path,help='also measure the frozen fit-only portfolios on their own panel')
    p.add_argument('--also',nargs='*',default=[],help='additional screen winners for all eight recipes')
    run(p.parse_args())

