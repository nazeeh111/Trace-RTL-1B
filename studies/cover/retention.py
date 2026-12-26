"""Compare an exact cell program to standard remapping of its RTL.

Diagnostic only. Always verify both products against the same source
twice before crediting either. The public RTL command deploys according
to the area after independent downstream synthesis.
"""
from search import sweep
from portable import load
from implement import (Path, torch, audit, CONTRACT, LIB_SHA, versions, product,
                       confirm, same_impl, digest, reason, check, cpu, time)
from proof import reference, inspect_source
from physical import route, consistent
import argparse
import json


def direct_pair(d,evidence,inputs,top,canonical,products,style,ref,platform):
    """Bind the independently proved structural bytes and baseline for route."""
    pairs=[]
    for stage,rep in [('initial','first'),('repeat','second')]:
        work=d/'comparison'/stage
        audit_row=evidence[stage]['rtl']
        impl=evidence[stage]['cells']
        source=(work/'rtl'/'spec.v').read_bytes()
        base=(work/'rtl'/'original_mapped.v').read_bytes()
        direct=(work/'cells'/'original_mapped.v').read_bytes()
        check(same_impl(audit_row['original_impl'],ref[rep]['impl']),'reference replay')
        check(digest(source)==audit_row['spec']==ref[rep]['spec'] and
              digest(direct)==impl['sha'] and direct==products[1] and
              digest(base)==ref[rep]['impl']['sha'],'mapped bytes')
        gate=d/('bind-'+stage)
        gate.mkdir()
        (gate/'spec.v').write_bytes(source)
        (gate/'original_mapped.v').write_bytes(base)
        (gate/'candidate_mapped.v').write_bytes(direct)
        binding=dict(source=digest(inputs),top=top,canonical=canonical,spec=digest(source),
                     original_impl=ref[rep]['impl'],result_impl=impl,mapping=style,
                     verified=evidence['verified'],proof='direct',scope='mapped netlist after SAT and CEC')
        audit.write(gate/'audit.json',binding)
        pair={}
        for k in ('original','candidate'):
            pair[k]=route(gate,d/(stage+'-'+k),platform,k,repair=True,targeted='guarded')
        pairs.append(pair)
    return pairs,consistent(*pairs)


def test(d,src,top,checkpoint,contract,benchmark,platform=None):
    d.mkdir(parents=True,exist_ok=False)
    start=cpu()
    now=time.monotonic()
    torch.set_num_threads(1)
    out=dict(accepted=False,source=digest(src),top=top,program='paired-flow',
             contract=contract,library=LIB_SHA,diagnostic=True,gpu_seconds=0)
    try:
        check(contract==CONTRACT,'missing contract')
        inspect_source(src,top,d/'input',benchmark)
        model,precision=load(checkpoint)
        mode,ports,s,metrics,merges=versions(src,top,d/'mapped',['abc','choices','twice'],benchmark)
        ok=[k for k,x in metrics.items() if x['met']]
        check('abc' in ok,'default missed timing')
        key=min(ok,key=lambda k:metrics[k]['area'])
        out.update(precision=precision,model=digest(checkpoint.read_bytes()),mapping=key,inputs=metrics)
        best=reference(d/'best',src,top,mode,key)
        check(best['valid'] and same_impl(best['second']['impl'],metrics[key]),'reference')
        y,trace=sweep(s,model,s.seed,421,strategy='flow',steps=8)
        products=product(s,y,top,ports,src,mode)
        out['search']=trace
        result=confirm(d/'comparison',src,top,mode,ports,products,key)
        out['measurement']=result
        check(result['verified'],result['reason'])
        check(same_impl(best['second']['impl'],result['repeat']['rtl']['original_impl']),'replay')
        out['mapped_saving']=1.-result['repeat']['cells']['area']/best['area'] if result['direct_gain'] else 0.
        out['rtl_saving']=1.-result['repeat']['rtl']['result_impl']['area']/best['area'] if result['rtl_gain'] else 0.
        if platform is not None and result['direct_gain']:
            pairs,valid=direct_pair(d,result,src,top,mode,products,key,best,platform)
            out['routes']=pairs
            out['routed_saving']=1.-pairs[0]['candidate']['area']/pairs[0]['original']['area'] if valid else 0.
            out['routed_verified']=valid
    except Exception as exc:out['reason']=reason(exc)
    out.update(cpu=cpu()-start,wall=time.monotonic()-now)
    audit.write(d/'report.json',out)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('top')
    p.add_argument('checkpoint',type=Path)
    p.add_argument('directory',type=Path)
    p.add_argument('--route',type=Path)
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--nangate45-2ns',action='store_const',const=CONTRACT,dest='contract')
    a=p.parse_args()
    report=test(a.directory,a.source.read_bytes(),a.top,a.checkpoint,a.contract,a.benchmark,a.route)
    print(json.dumps({k:v for k,v in report.items() if k.endswith('saving') or k in ('mapping','cpu','reason')}))
