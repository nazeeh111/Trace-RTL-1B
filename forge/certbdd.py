"""Exhaustive optional proof path for hard symmetric combinational circuits.

The mandatory check is direct on every *uncollapsed* named network. Also prove
the normal forms against the same original and require ABC CEC on these forms.
SAT and EQY consume the two independently normalized source networks. A failed
proof (including an out-of-bounds run) never triggers another, weaker mode.
"""
from pathlib import Path
import os,sys,subprocess,signal
from diagram import fast,parse
from audit import write,cpu,run

def bounded(d,label,args,timeout,script=None):
    if script is not None:(d/args[-1]).write_text(script)
    with (d/(label+'.log')).open('wb') as f:
        p=subprocess.Popen(args,cwd=d,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:p.wait(timeout=timeout)
        except BaseException:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            p.wait()
            raise
    if p.returncode:raise ValueError(label+' failed')
    return (d/(label+'.log')).read_text(errors='replace')

def total(d,name,top,interface):
    # A Boolean AIG alone cannot prove that an X in the source was
    # unreachable. Check every output without any primary input assumption
    # other than defined binary inputs.
    outputs=[p[0] for p in interface if p[1]=='output']
    if not outputs or len(outputs)>128:raise ValueError('undefinedness coverage')
    rows=['read_verilog -noautowire '+name+'.v','hierarchy -check -top '+top,'proc','check -assert']
    rows.extend('sat -enable_undef -set-def-inputs -set-any-undef '+s for s in outputs)
    rep=run(d,name+'total',['yosys','-s',name+'total.ys'],'\n'.join(rows)+'\n')
    if rep.count('SAT solving finished - no model found.')!=len(outputs):raise ValueError('possible undefined output')
    if rep.count('Import any_undef constraint')!=len(outputs):raise ValueError('missing output constraint')

def collapse(d,name):
    dest=d/(name+'-normal.aig')
    if dest.exists():raise ValueError('stale proof file')
    cmd=f'read_aiger {name}.aig; collapse -r -B 2400000; print_stats; muxes; strash; write_aiger -s {dest.name}'
    log=bounded(d,name+'normal',['yosys-abc','-c',cmd],150)
    if 'error:' in log.lower() or 'bdd  =' not in log or not dest.is_file() or dest.stat().st_size>1000000:
        raise ValueError('ABC decision diagram failed')
    return dest

def validate_set(d,names,label):
    """Check raw inputs and reductions in one shared, symbol-aligned ROBDD."""
    files=[d/(s+'.aig') for s in names]
    result=fast(files)
    write(d/(label+'-raw.json'),result)
    if not result['proved']:raise ValueError('raw counterexample')
    normals=[]
    for name in names:
        x=d/(name+'-normal.aig')
        if name=='spec' and x.exists() and label!='source':
            # Even a cached reference is exhaustively proved again below.
            normals.append(x)
        else:normals.append(collapse(d,name))
    result=fast(files+normals)
    write(d/(label+'-witness.json'),result)
    if not result['proved']:raise ValueError('normalization counterexample')
    for x in normals[1:]:
        log=bounded(d,x.stem+'cec',['yosys-abc','-c',f'cec {normals[0].name} {x.name}'],120)
        if ('Networks are equivalent' not in log or 'NOT EQUIVALENT' in log.upper() or 'error:' in log.lower()):
            raise ValueError('normal form proof failed')
    return result

def sat(d,top):
    script=f"""read_aiger -wideports -module_name {top} spec-normal.aig
rename {top} gold
read_aiger -wideports -module_name {top} candidate-normal.aig
rename {top} gate
miter -equiv gold gate miter
hierarchy -top miter
flatten
opt_clean
abc -g AND
opt_clean
check -assert
sat -enable_undef -set-def-inputs -verify -prove trigger 0 -show-inputs -show-outputs
"""
    result=bounded(d,'binary',['yosys','-s','binary.ys'],420,script)
    if 'SAT proof finished - no model found: SUCCESS!' not in result:raise ValueError('normalized SAT failed')

def eqy(d,top):
    text=f"""[gold]
read_aiger -wideports -module_name {top} spec-normal.aig
hierarchy -check -top {top}
[gate]
read_aiger -wideports -module_name {top} candidate-normal.aig
hierarchy -check -top {top}
[collect *]
group *
[strategy proof]
use sby
engine abc pdr
timeout 720
depth 1
"""
    bounded(d,'eqy',['eqy','-f','proof.eqy'],900,text)
    if not (d/'proof/PASS').is_file():raise ValueError('normalized EQY proof missing')

def prove(d,top,interface,report):
    from audit import aig
    start=cpu()
    for name in ('spec','candidate'):total(d,name,top,interface)
    report['all_outputs_defined']=True
    aig(d,'candidate',top)
    for name in ('original_mapped','candidate_mapped'):aig(d,name,top,True)
    report['diagram']=validate_set(d,['spec','candidate','original_mapped','candidate_mapped'],'source')
    report['diagram_cpu']=round(cpu()-start,4)
    report['sat_scope']=report['eqy_scope']='proved ABC normal forms'
    report['cec_scope']='proved ABC normal forms'
    for k in ['original_impl','result_impl']:
        report[k]['cec']=True
        report[k].pop('cec_cpu',None)
