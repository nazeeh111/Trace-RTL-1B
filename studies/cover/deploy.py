"""Fail-closed RTL delivery with a separately labeled mapped-cell generator.

Run in a fresh process with trusted combinational Verilog. An optional
route request makes repeated physical improvement mandatory. Returning
the input is never a claim about its own correctness.
"""
from search import sweep
from portable import load
from implement import (versions, product, CONTRACT, LIB_SHA, cpu, digest, reason,
                       torch, same_impl, Path, check, audit, time, json, infer)
from proof import certify, reference, inspect_source
from physical_comparison import compare as compare_physical
from physical import consistent
from actions import UNIT, HERE
import tempfile
import resource
import argparse
import sys


def synthesis(root,source,top,canonical,strict):
    reports={}
    for k in audit.MAPS if strict else ('abc',):
        item=reference(root/k,source,top,canonical,k)
        audit.write(root/(k+'.json'),item)
        check(item['verified'] and item['source']==digest(source),'unverified reference '+k)
        reports[k]=item
        check(k!='abc' or item['valid'],'default misses timing')
    return reports


def propose(d,source,top,benchmark,checkpoint,paired,policy):
    t=cpu()
    torch.set_num_threads(1)
    model,precision=load(checkpoint)
    weight=digest(Path(checkpoint).read_bytes())
    loaded=cpu()-t
    styles=['abc','choices','twice'] if paired else ['abc']
    with tempfile.TemporaryDirectory(dir=d) as scratch:
        canonical,ports,s,metrics,merges=versions(source,top,Path(scratch)/'inputs',styles,benchmark)
    prepared=cpu()-t-loaded
    start=cpu()
    if policy=='direct':
        plan=infer(model,s,s.seed)[0]
        info=dict(steps=1)
    elif policy=='cleanup':
        plan=s.descend(infer(model,s,s.seed)[0])[1]
        info=dict(steps=1,sweeps=4)
    elif policy in ('flow','path','bias'):
        plan,info=sweep(s,model,s.seed,421,strategy=policy,steps=8)
    else:raise ValueError('unregistered decision')
    candidate,_,predicted=product(s,plan,top,ports,source,canonical)
    metadata=dict(precision=precision,model=weight,policy=policy,styles=styles,
                  merge=merges,classes=s.a.n,actions=s.a.count,search=info,
                  setup_cpu=loaded,preparation_cpu=prepared,generation_cpu=cpu()-start,
                  predicted_area=predicted*UNIT/1000,
                  predicted_scope='internal cell program before resynthesis')
    return candidate,canonical,metrics,metadata


def replay_input(source,top,path,benchmark,route,contract):
    path=Path(path)
    prior=json.loads((path/'report.json').read_bytes())
    candidate=(path/'result.v').read_bytes()
    check(prior['accepted'] is True and prior['source']==digest(source) and prior['top']==top and
          prior['result']==prior['candidate']==digest(candidate) and prior['contract']==contract and
          prior['library']==LIB_SHA and prior['benchmark'] is benchmark and
          prior['route'] is route and prior['kind']=='cover-rtl-v1','invalid replay request')
    return prior,candidate


def optimize(source,top,directory,*,contract=None,checkpoint=None,benchmark=False,
             paired=False,policy='flow',best_of_eight=False,platform=None,replay=None):
    src=bytes(source)
    d=Path(directory)
    d.mkdir(exist_ok=False,parents=True)
    out=d/'result.v'
    out.write_bytes(src)
    w=time.monotonic()
    t=cpu()
    rec=dict(kind='cover-rtl-v1',source=digest(src),top=top,benchmark=benchmark,
             library=LIB_SHA,contract=contract,route=platform is not None,
             accepted=False,result=digest(src),gpu_seconds=0,reason='incomplete')
    report=d/'report.json'
    audit.write(report,rec)
    try:
        check(contract==CONTRACT,'explicit Nangate45 2 ns contract required')
        check(type(benchmark) is bool and type(best_of_eight) is bool and type(paired) is bool,
              'invalid option')
        _,canonical=inspect_source(src,top,d/'front',benchmark)
        if replay is not None:
            check(checkpoint is None and not paired,'replay uses the prior contract without weights')
            old,candidate=replay_input(src,top,replay,benchmark,platform is not None,contract)
            check(not best_of_eight or old['best_of_eight'] is True,'weaker replay contract')
            best_of_eight=old['best_of_eight']
            check(type(best_of_eight) is bool and
                  set(old['references'])==set(audit.MAPS if best_of_eight else ('abc',)),'invalid comparison')
            rec['replay']=True
        rec['best_of_eight']=best_of_eight
        refs=synthesis(d/'references',src,top,canonical,best_of_eight)
        rec['references']={k:{field:v[field] for field in ('area','slack','valid','cpu')}
                           for k,v in refs.items()}
        comparator=min((k for k in refs if refs[k]['valid']),key=lambda k:refs[k]['area'])
        rec['comparator']=comparator
        if replay is None:
            if checkpoint is None:checkpoint=HERE/'weights'/'price643-int8.safetensors'
            candidate,mode,anchors,summary=propose(d,src,top,benchmark,checkpoint,paired,policy)
            rec['generation']=summary
            check(canonical==mode and all(same_impl(r,refs[k]['second']['impl'])
                  for k,r in anchors.items() if k in refs),'source mapping changed')
            check(summary['generation_cpu']<=180.,'proposal over budget')
        rec['candidate']=digest(candidate)
        check(candidate!=src,'unchanged')
        # Predicted area never reaches the acceptance condition.
        evidence=certify(d/'evidence',src,candidate,top,canonical=canonical,route=platform,
                         targeted='guarded' if platform is not None else False)
        rec['evidence']=evidence
        check(evidence.get('accepted'),evidence.get('reason','proof failed'))
        impl=evidence['independent']
        check(impl['sat'] and impl['eqy'] and impl['all_outputs_defined'] and impl['simulation'] and
              same_impl(impl['original_impl'],refs['abc']['second']['impl']),'incomplete replay')
        actual=impl['result_impl']
        base=refs[comparator]['area']
        check(actual['met'] and actual['slack']>=0 and 0<actual['area']<base,'no comparator gain')
        if best_of_eight and platform is not None:
            routed=compare_physical(d/'strong',src,top,canonical,refs,platform,evidence)
            rec['routed_comparator']=routed
            check(routed['verified'],'unverified routed comparison')
        if replay is not None:
            other=old['evidence']['independent']
            check(all(same_impl(other[k],impl[k]) for k in ('result_impl','original_impl'))
                  and comparator==old['comparator'] and old['measured_area']==actual['area']
                  and old['slack']==actual['slack'] and old['saving']==1.-actual['area']/base,
                  'implementation replay changed')
            for k,r in rec['references'].items():
                check(all(r[v]==old['references'][k][v] for v in ('area','slack','valid')),
                      'synthesis comparator changed')
            if platform is not None:
                check(consistent(old['evidence']['routing_replay'],evidence['routing_replay']),
                      'routed replay changed')
                if best_of_eight:
                    check(consistent(old['routed_comparator']['second'],routed['second']),
                          'strong routed replay changed')
        temp=d/'delivery.partial'
        temp.write_bytes(candidate)
        check(digest(temp.read_bytes())==rec['candidate'],'write failure')
        rec.update(accepted=True,result=rec['candidate'],reason='independently verified',
                   measured_area=actual['area'],slack=actual['slack'],saving=1.-actual['area']/base)
    except Exception as exc:
        rec.update(reason=reason(exc),accepted=False,result=digest(src))
    rec.update(cpu=cpu()-t,wall=time.monotonic()-w,peak_kib=resource.getrusage(0).ru_maxrss)
    audit.write(report,rec)
    if rec['accepted']:
        try:temp.replace(out)
        except OSError:
            # A failed atomic replace leaves the source in place.
            rec.update(reason='delivery write failed',accepted=False,result=digest(src))
            audit.write(report,rec)
    result=out.read_bytes()
    check(digest(result)==rec['result'],'result changed')
    return result,rec


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('top')
    p.add_argument('directory',type=Path)
    p.add_argument('--nangate45-2ns',action='store_const',const=CONTRACT,dest='contract')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--route',dest='platform',type=Path)
    p.add_argument('--policy',choices=('flow','path','bias','cleanup','direct'),default='flow')
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--paired',action='store_true')
    p.add_argument('--best-of-eight',action='store_true')
    p.add_argument('--replay',type=Path)
    opts=vars(p.parse_args())
    opts['source']=opts['source'].read_bytes()
    _,record=optimize(**opts)
    print(json.dumps({k:v for k,v in record.items() if k in (
          'accepted','reason','result','cpu','wall','saving','measured_area','slack')}))
