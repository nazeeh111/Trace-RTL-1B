"""Double-check synthesis references and candidate RTL under one explicit contract."""
from pathlib import Path
import sys,time,json,tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import audit
from audit import (setup,implement,digest,aig,all_defined,frontend,check_syntax,check_protected,
                   unrestricted,cpu,write,run,MAPS)
from optimize import inspect_source,certify,CONTRACT
from flow import LIB_SHA

def reason(err):
    # Omit subprocess payloads and arbitrary host paths in research receipts.
    import subprocess
    if isinstance(err,subprocess.TimeoutExpired):return 'timeout'
    note=str(err)
    if '/' in note or '\\' in note or '\n' in note:return type(err).__name__
    return (type(err).__name__+' '+note)[:156]

def mapped_proof(d,top):
    # Import cell functions explicitly. Keep the design ports through flattening.
    log=run(d,'mappedproof',['yosys','-s','mappedproof.ys'],f'''read_liberty -ignore_miss_func cells.lib
read_verilog -noautowire original_mapped.v
hierarchy -check -top {top}
proc
flatten
opt_clean
check -assert
rename {top} cells
read_verilog -noautowire spec.v
proc
rename {top} ref
miter -equiv -flatten ref cells combined
prep -top combined
check -assert
sat -enable_undef -set-def-inputs -verify -prove trigger 0
''')
    if log.count('SAT proof finished - no model found: SUCCESS!')!=1:raise ValueError('mapped SAT')

def reference_once(d,source,top,canonical,style,independent):
    setup(d)
    spec=unrestricted(source) if canonical else source
    check_syntax(spec,canonical)
    (d/'spec.v').write_bytes(spec)
    (d/'original.v').write_bytes(source)
    ports=frontend(d,'spec',top)
    check_protected(d,'spec',top,ports,canonical)
    all_defined(d,'spec',top,ports)
    from procedural import translation
    drivers=translation(spec)
    additional={}
    if drivers:
        from structured import prove
        additional['process']=prove(d,top,drivers,ports)
    aig(d,'spec',top)
    impl=implement(d,'original',top,style)
    if not impl['cec']:raise ValueError('unverified reference')
    if independent:mapped_proof(d,top)
    return dict(spec=digest(spec),interface=ports,defined=True,impl=impl,sat=independent,**additional)

def same_impl(a,b):
    return all(a[k]==b[k] for k in ('area','sha','met','slack','constants','cec'))

def reference(d,source,top,canonical,style):
    start=cpu();tic=time.monotonic()
    record=dict(source=digest(source),top=top,mapping=style,library=LIB_SHA,contract=CONTRACT,verified=False,valid=False)
    try:
        first=reference_once(d/'first',source,top,canonical,style,False)
        record['first']=first
        other=reference_once(d/'second',source,top,canonical,style,True)
        record['second']=other
        a,b=first['impl'],other['impl']
        if (first['spec']!=other['spec'] or first['interface']!=other['interface']
                or not same_impl(a,b) or not other['sat']):
            raise ValueError('reference replay mismatch')
        record.update(verified=True,valid=bool(a['met'] and a['slack']>=0),area=a['area'],slack=a['slack'])
    except Exception as err:
        record['reason']=reason(err)
    record.update(cpu=round(cpu()-start,4),wall=round(time.monotonic()-tic,4))
    return record

def trial(root,source,candidate,top,canonical,base):
    t=cpu();w=time.monotonic()
    record=dict(eligible=False,accepted=False,source=digest(source),candidate=digest(candidate))
    if source==candidate:
        record.update(reason='unchanged',area=base.get('area'),slack=base.get('slack'),unchanged=True)
    else:
        try:
            evidence=certify(root,source,candidate,top,canonical=canonical)
            record['evidence']=evidence
            right=evidence['check']
            if not right.get('verified'):raise ValueError('incomplete audit')
            if right.get('mapping')!='abc' or not base['verified'] or not same_impl(
                    right['original_impl'],base['second']['impl']):
                raise ValueError('reference changed')
            result=right['result_impl']
            record.update(area=result['area'],slack=result['slack'],verified=True,
                          eligible=right['eligible'],reason=evidence['reason'])
            if evidence['accepted'] and base['valid']:
                record.update(accepted=True,saved=round(1.-result['area']/base['area'],9))
        except Exception as err:record.update(reason=reason(err))
    record.update(cpu=round(cpu()-t,4),wall=round(time.monotonic()-w,4))
    return record

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('top')
    p.add_argument('out',type=Path)
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--maps',choices=list(MAPS),nargs='+',default=list(MAPS))
    args=p.parse_args()
    src=args.source.read_bytes()
    args.out.mkdir(parents=True)
    _,known=inspect_source(src,args.top,args.out/'front',args.benchmark)
    for key in args.maps:
        path=args.out/key
        result=reference(path,src,args.top,known,key)
        write(path/'reference.json',result)
        print(key,result.get('area'),result.get('slack'),result.get('reason'),result['cpu'],flush=True)
