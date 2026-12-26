"""Map validated sources and independently measure behavioral and direct products.

A cell price in a program is never sufficient for accepting RTL. This module
returns diagnostics. The installable command separately gates replacement.
"""
from fit import read_model, torch
from actions import FORGE, Path, Network, check, sys, cpu, UNIT
from generative import inputs, infer
from hardware import render, interface, extract
from splice import join, dependence
import time
import json
import re
import tempfile
sys.path.insert(0,str(FORGE/'evaluation'))
from proof import (inspect_source, CONTRACT, LIB_SHA, digest, reason, mapped_proof, same_impl)
import audit
from dialect import inherit
from flow import setup, run


def versions(source,top,d,styles,benchmark=False):
    """Reconstruct alternative mappings. No caller-supplied Yosys commands."""
    d.mkdir(parents=True)
    mod,canonical=inspect_source(source,top,d/'front',benchmark)
    ports=interface(mod)
    ref=audit.unrestricted(source) if canonical else source
    total={}
    networks={}
    for style in styles:
        check(style in audit.MAPS and style not in total,'invalid synthesis plan')
        wd=d/style
        setup(wd)
        (wd/'spec.v').write_bytes(ref)
        (wd/'original.v').write_bytes(source)
        audit.aig(wd,'spec',top)
        result=audit.implement(wd,'original',top,style)
        module=json.loads((wd/'original_mapped.json').read_bytes())['modules'][top]
        net=extract(module,ports)
        a=Network(net)
        check(abs(result['area']-a.source*UNIT/1000)<1.e-5,'map disagrees with cell library')
        total[style]=result
        networks[style]=a
    check(total,'empty synthesis plan')
    if len(networks)>1:
        a,merges=join(list(networks.values()))
    else:a=next(iter(networks.values()));merges={}
    check(a.n<=65000 and a.count<=500000,'proposal graph size')
    return canonical,ports,inputs(a),total,merges


def product(s,plan,top,ports,source,canonical):
    predicted,refs,net=s.a.walk(plan,True)
    check(predicted==s.update(plan)[0],'cross-check price')
    rtl,mapped,total=render(net,ports,top)
    check(total==predicted,'written cost mismatch')
    rtl=inherit(source,rtl,canonical)
    return rtl,mapped,total


def direct(wd,source,top,canonical,structural,ports,price):
    """Elaborate named cell instances directly with no optimization.

    Compare against original RTL in separate Yosys SAT and ABC CEC runs.
    Recompute area from stat, cross-check from JSON, and time every pin.
    """
    setup(wd)
    spec=audit.unrestricted(source) if canonical else source
    (wd/'spec.v').write_bytes(spec)
    (wd/'original_mapped.v').write_bytes(structural)
    audit.validate(top)
    out=run(wd,'area',['yosys','-s','area.ys'],f'''read_liberty -lib -ignore_miss_func cells.lib
read_verilog -noautowire original_mapped.v
hierarchy -check -top {top}
check -assert
stat -liberty cells.lib
write_json checked.json
''')
    check('Warning:' not in out and 'Area for cell type' not in out,'structural warning')
    raw=re.findall(r'Chip area for module .*?: ([\d.]+)',out)
    check(len(raw)==1 and 0<float(raw[0])<float('inf'),'stat')
    area=float(raw[0])
    module=json.loads((wd/'checked.json').read_bytes())['modules'][top]
    net=extract(module,ports)
    check(abs(area-price*UNIT/1000)<1.e-5 and Network(net,cap=1,width=2).source==price,
          'netlist area mismatch')
    pins=audit.constants(module)
    audit.aig(wd,'spec',top)
    audit.aig(wd,'original_mapped',top,True)
    audit.compare(wd,'original_mapped')
    mapped_proof(wd,top)
    slack=audit.timing(wd,'original',top,pins)
    check(digest((wd/'original_mapped.v').read_bytes())==digest(structural),'changed netlist')
    return dict(area=area,slack=slack,met=slack>=0,sha=digest(structural),
                constants=pins,cec=True,sat=True,interface=ports)


def measure(wd,source,top,canonical,candidate,structural,ports,price,style='abc'):
    """Reject ambiguous ports, incomplete timing or any proof error.

    Return a record only after both representations pass all checks.
    Independent replay is required before either product can be credited.
    """
    t=cpu()
    proof=audit.audit(wd/'rtl',source,candidate,top,canonical=canonical,style=style,replay=True)
    check(proof.get('verified'),proof.get('error','RTL proof'))
    check(proof['interface']==ports and proof['eqy'] and proof['sat']
          and proof['all_outputs_defined'] and proof['simulation'],'incomplete RTL check')
    rtl_time=cpu()-t
    impl=direct(wd/'cells',source,top,canonical,structural,ports,price)
    check(impl['constants']==proof['original_impl']['constants'],'constant pin mismatch')
    return dict(cells=impl,rtl=proof,rtl_cpu=rtl_time,cells_cpu=cpu()-t-rtl_time)


def replay_pair(a,b):
    check(a['cells']==b['cells'],'direct replay mismatch')
    for part in ('original_impl','result_impl'):
        check(same_impl(a['rtl'][part],b['rtl'][part]),'mapped replay mismatch')
    for part in ('source','spec','candidate','mapping','interface','simulation'):
        check(a['rtl'][part]==b['rtl'][part],'RTL replay mismatch')


def confirm(d,source,top,canonical,ports,products,style='abc'):
    start=time.monotonic()
    t=cpu()
    rtl,structural,price=products
    record=dict(verified=False,accepted=False,direct_gain=False,rtl_gain=False,
                source=digest(source),candidate=digest(rtl),cells=digest(structural),
                predicted=price,top=top,canonical=canonical,style=style,contract=CONTRACT,library=LIB_SHA)
    try:
        for key in ('initial','repeat'):
            result=measure(d/key,source,top,canonical,rtl,structural,ports,price,style)
            record[key]=result
            if key=='initial':
                base=result['rtl']['original_impl']
                cont=result['rtl']['result_impl']
                mapped=result['cells']
                # No credit in either category if reference is timing invalid.
                if not base['met'] or all(not x['met'] or x['area']>=base['area'] for x in (cont,mapped)):
                    record.update(reason='no timing-clean saving on first implementation')
                    break
        if 'repeat' in record:
            replay_pair(record['initial'],record['repeat'])
            record['verified']=True
            record['direct_gain']=mapped['met'] and mapped['area']<base['area']
            record['rtl_gain']=cont['met'] and cont['area']<base['area']
            record['reason']='diagnostic only'
    except Exception as e:
        record['reason']=reason(e)
    record.update(cpu=cpu()-t,wall=time.monotonic()-start)
    return record


if __name__=='__main__':
    import argparse
    from synthetic import Task
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--styles',nargs='+',default=['abc'])
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--file',type=Path)
    parser.add_argument('--top',default='top')
    parser.add_argument('--benchmark',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    d=args.directory
    model=read_model(args.checkpoint)
    source=args.file.read_bytes() if args.file else Task(args.seed).render(0).encode()
    c,ports,s,ref,joins=versions(source,args.top,d/'network',args.styles,args.benchmark)
    y,_,_=infer(model,s,s.seed)
    cost,proposal=s.descend(y)
    code=product(s,proposal,args.top,ports,source,c)
    print('program',s.a.n,s.a.count,ref['abc']['area'],cost*UNIT/1000,flush=True)
    rep=confirm(d/'implementation',source,args.top,c,ports,code)
    (d/'report.json').write_text(json.dumps(rep,sort_keys=True,indent=2)+'\n')
    if 'initial' not in rep:
        # Retain the failing diagnostic locally. Do not emit a result.
        raise RuntimeError(rep['reason'])
    print('replayed',rep['verified'],'direct',rep['direct_gain'],'rtl',rep['rtl_gain'],rep['reason'])
