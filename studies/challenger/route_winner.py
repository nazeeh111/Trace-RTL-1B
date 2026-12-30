"""Regenerate a development policy's trajectory before matched physical runs.

Accept only a three-measurement RTL screen. Verify that the identities of
all three choices, including responses to previous measurements, survive
reconstruction using the stated weights. Repeat the project's native
physical comparison twice. Keep a failed route in the record.
"""
from processor_study import (Path,sha,raw,require,json,source,library,Jurors,advisors,
    cpu,torch,argparse,rtl,measure,best,code as source_code)
from ballot import reported
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'independent'))
import aiger_adapter
from longcheck import allowance,measure as evaluate,MAPS,SimpleNamespace,code as audit
from physical import consistent


def code():
    return sha(Path(__file__).read_bytes()+(source_code()+audit()+aiger_adapter.signature()).encode())


def replay(a):
    doc=json.loads(a.previous.read_bytes())
    cfg=doc['identity']
    require(cfg['engine']==source_code() and cfg['instrument']=='rtl','screen type or code changed')
    src,s,_,field=source(a.source,library(),cfg['options'])
    field.explore()
    require(cfg['source']==sha(src) and cfg['panel']==field.seal() and s.top==doc['top'],'different panel')
    key=a.policy.removesuffix('_adapt')
    models,manifest=advisors([(key,x) for x in a.weights])
    require(cfg['weights'].get(key,[])==manifest.get(key,[]),'model mismatch')
    voter=Jurors.explore(field,models)
    require(key in voter.pred or key in ('hardware','prior','small'),'no such method')
    if key in voter.pred:flat=voter.static([key])[key]
    else:flat=voter.static([])[key]
    texts={}
    observed={}
    past=[]
    checked=[]
    for j in range(3):
        if key==a.policy:idx=flat[j]
        else:idx=voter.serial([key],{key:past})[key]
        h=voter.keys[idx]
        require(h==doc['nominated'][a.policy][j],'submission changed')
        proof=dict(field.check([h]))[h]
        text=rtl(s,field.graph[h])
        require(sha(text)==doc['proofs'][h]['rtl'],'RTL mismatch')
        values=measure(text,s.top)
        compact={k:values[k] for k in ('area','slack','sha')}
        require(all(doc['measured'][h][k]==v for k,v in compact.items()),'resynthesis changed')
        checked.append(dict(graph=h,rtl=sha(text),implementation=compact))
        texts[h]=text
        observed[h]=values
        past.append((idx,reported(values)))
        print('replayed',j+1,h,compact,flush=True)
    h=best(observed,doc['nominated'][a.policy])
    require(h and h==doc['winners'][a.policy],'not the smallest timely candidate')
    history=dict(code=code(),source=sha(src),model=manifest,policy=a.policy,history=checked,graph=h,
             candidate=sha(texts[h]),screen=cfg['panel'],eqy_allowance=a.timeout)
    return src,s.top,texts[h],history


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=cpu()
    src,top,text,note=replay(a)
    key=a.source.stem
    a.tag=a.policy
    with allowance(a.timeout),aiger_adapter.using():
        evaluate(a,SimpleNamespace(top=top),src,text,note,key)
    root=a.out/key/a.tag/a.reference
    records=[json.loads((root/(str(i)+'.json')).read_bytes()) for i in range(2)]
    for r in records:
        q=r['proof']
        print('verified',q.get('verified'),q.get('sat'),q.get('eqy'),q.get('original_impl'),q.get('result_impl'),
              q.get('error'),flush=True)
        require(q.get('verified') and q.get('eqy') and q.get('sat')
             and q['original_impl']['cec'] and q['result_impl']['cec'],'source or map proof')
        require(q['source']==sha(src) and q['candidate']==sha(text),'wrong audit')
    print('repeatable physical gain',consistent(*records),'cpu',round(cpu()-t,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','previous','platform','out'):p.add_argument(name,type=Path)
    p.add_argument('--side',type=int,required=True)
    p.add_argument('--policy',required=True)
    p.add_argument('--weights',nargs='*',type=Path,default=[])
    p.add_argument('--reference',choices=MAPS,default='abc')
    p.add_argument('--timeout',type=int,default=1800)
    run(p.parse_args())

