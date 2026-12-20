"""Independent source, netlist and timing checks for flat binary combinational RTL."""
from pathlib import Path
import json,re,sys,shutil,os,resource,time,subprocess,argparse
sys.path.append(str(Path(__file__).resolve().parents[1]))
from flow import digest,setup,run

BASIC='abc -liberty cells.lib'
MAPS={'abc':BASIC,'area':BASIC+' -script +strash;ifraig;scorr;dc2;&get,-n;&dch,-f;&nf,-a;&put',
      'choices':BASIC+' -script +strash;ifraig;dc2;balance;dch;amap,-F,4,-A,8,-m',
      'relaxed':BASIC+' -script +strash;ifraig;scorr;dc2;&get,-n;&dch;&nf,-C,32,-F,8,-R,150;&put',
      'explore':BASIC+' -script +strash;ifraig;&get,-n;&syn2;&put;dc2;balance;dch;map,-a',
      'map':BASIC+' -script +strash;dc2;map','fast':BASIC+' -fast',
      'twice':BASIC+'\nclean\nread_liberty -ignore_miss_func cells.lib\nflatten\nopt\ntechmap\nopt\n'+BASIC}
STEPS='''create_clock -name virtual -period 2.0
set_input_delay -clock virtual 0.1 [all_inputs]
set_output_delay -clock virtual 0.1 [all_outputs]
set_input_transition 0.05 [all_inputs]
set_load 5 [all_outputs]
check_setup -verbose
report_checks -path_delay max -digits 6
report_worst_slack -max -digits 6
'''
def cpu():
    return time.process_time()+sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])
def validate(top):
    if not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',top):raise ValueError('top')
def write(path,obj):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(path)

def unrestricted(src):
    # Prove against plain ordered case semantics too. Never depend on a
    # parallel-case directive to suppress a counterexample.
    return re.sub(rb'//\s*synopsys\s+parallel_case[ \t]*(?=\r?\n)',b'',src)
def check_syntax(src,canonical=False):
    from procedural import recognize
    from dialect import lexical
    if not canonical:src=lexical(src)[0]
    if recognize(src):return True
    if len(src)>1_000_000 or re.search(rb"(?i)\b(?:initial|generate|parameter|localparam|genvar|posedge|negedge|assume|assert|restrict|cover|inout|tri|tri0|tri1|wand|wor|specify|defparam|force|release|always\w*|trireg|tran|supply0|supply1|primitive|rand|extern)\b|[\x60#]|\(\*|//[^\n]*(?:translate|full_case|parallel_case)|/\*[^*]*(?:translate|full_case|parallel_case)",src):
        raise ValueError('unsupported syntax or assumption')
    if len(re.findall(rb'\bmodule\b',src))!=1:raise ValueError('one module required')
    if not canonical and re.search(rb"(?i)\b(?:reg|function|task|case[zx]?|begin|end|integer|time)\b|[$\\]|'s?[bdoh][a-f0-9_]*[xz?]",src):
        raise ValueError('continuous assignments only')
def frontend(d,name,top):
    validate(top)
    s=run(d,name+'front',['yosys','-s',name+'front.ys'],f'''read_verilog -noautowire {name}.v
hierarchy -check -top {top}
proc
check -assert
write_json {name}_front.json
opt
check -assert
write_json {name}_opt.json
''')
    if 'Warning:' in s:raise ValueError('frontend warning')
    mod=json.loads((d/(name+'_front.json')).read_text())['modules'][top]
    if mod.get('memories') or mod.get('parameter_default_values'):raise ValueError('memory or parameters')
    interface=[]
    for port,p in mod['ports'].items():
        if p['direction'] not in ('input','output') or not re.fullmatch(r'[A-Za-z_]\w*',port):raise ValueError('port')
        interface.append((port,p['direction'],len(p['bits']),p.get('signed',0),p.get('offset',0),p.get('upto',0)))
    if {x[1] for x in interface}!={'input','output'}:raise ValueError('ports')
    if any(re.search(r'(?i)ff|sr$|clock|latch|mem|assert|assume|check|cover|any|init|past|tribuf',c['type'])
           or not c['type'].startswith('$') for c in mod['cells'].values()):
        raise ValueError('not a flat combinational module')
    return interface

PROTECTED=re.compile(r'clk|clock|reset|rst|scan_|test_mode|gated_clk',re.I)
def check_protected(d,name,top,interface,canonical=False):
    """Only pinned benchmark shells may have wholly disconnected inputs."""
    names=[x for x in interface if PROTECTED.search(x[0])]
    if not names:return
    if not canonical:raise ValueError('protected clock, reset or test port')
    # Before dead logic removal. Aliases of any input or output and even
    # dead fanouts are forbidden. Check the candidate separately as well.
    mod=json.loads((d/(name+'_front.json')).read_text())['modules'][top]
    used={b for c in mod['cells'].values() for w in c['connections'].values() for b in w}
    for port,direction,*_ in names:
        bits=set(mod['ports'][port]['bits'])
        rest={b for p,x in mod['ports'].items() if p!=port for b in x['bits']}
        if (direction!='input' or any(type(b)!=int for b in bits)
                or (bits & used) or (bits & rest)):
            raise ValueError('connected clock, reset or test port')

def all_defined(d,name,top,interface):
    """Is there a binary input that makes any output bit undefined?"""
    validate(top)
    outputs=[x[0] for x in interface if x[1]=='output']
    if not outputs or not all(re.fullmatch(r'[A-Za-z_]\w*',x) for x in outputs):
        raise ValueError('invalid definedness query')
    # Yosys parses a comma list as a concatenation, so this is one
    # existential check across the complete output vector.
    result=run(d,name+'defined',['yosys','-s',name+'defined.ys'],f'''read_verilog -noautowire {name}.v
hierarchy -check -top {top}
proc
check -assert
sat -enable_undef -set-def-inputs -set-any-undef {','.join(outputs)}
''')
    if ('Warning:' in result or result.count('Import any_undef constraint')!=1 or
            result.count('SAT solving finished - no model found.')!=1):
        raise ValueError('possibly undefined output')

def source_sat(d,top):
    result=run(d,'binary',['yosys','-s','binary.ys'],f'''read_verilog -noautowire spec.v
proc
rename {top} gold
read_verilog -noautowire candidate.v
proc
rename {top} gate
miter -equiv -flatten gold gate miter
prep -top miter
check -assert
sat -enable_undef -set-def-inputs -verify -prove trigger 0 -show-inputs -show-outputs
''')
    if 'SAT proof finished - no model found: SUCCESS!' not in result:raise ValueError('source proof')
def eqy(d,top):
    run(d,'eqy',['eqy','-f','proof.eqy'],f'''[gold]
read_verilog -noautowire spec.v
prep -top {top}
[gate]
read_verilog -noautowire candidate.v
prep -top {top}
[collect *]
group *
[strategy proof]
use sat
depth 1
''')
    if not (d/'proof/PASS').is_file():raise ValueError('EQY proof missing')
def aig(d,name,top,mapped=False):
    read='read_liberty -ignore_miss_func cells.lib\n' if mapped else ''
    run(d,name+'aig',['yosys','-s',name+'aig.ys'],read+f'''read_verilog -noautowire {name}.v
hierarchy -check -top {top}
proc
flatten
opt
techmap
opt
check -assert
aigmap
clean
write_aiger -symbols {name}.aig
''')
def compare(d,name):
    result=run(d,name+'cec',['yosys-abc','-c',f'cec spec.aig {name}.aig'])
    if 'Networks are equivalent' not in result or 'NOT EQUIVALENT' in result.upper():raise ValueError('netlist proof failed')

def constants(design):
    pins={}
    for name,p in design['ports'].items():
        if p['direction']!='output':continue
        n=len(p['bits'])
        for j,bit in enumerate(p['bits']):
            if bit not in ('0','1'):continue
            if p.get('upto') or p.get('offset'):raise ValueError('constant pin indexing')
            pins[name+(f'[{j}]' if n>1 else '')]=bit
    return pins
def timing(d,name,top,pins):
    report=run(d,name+'sta',['openroad','-no_init','-threads','1','-exit',name+'.tcl'],f'''read_lef tech.lef
read_lef macro.lef
read_liberty cells.lib
read_verilog {name}_mapped.v
link_design {top}
'''+STEPS)
    return parse_timing(report,pins)

def parse_timing(report,pins):
    if 'error' in report.lower():raise ValueError('timing engine error')
    warnings=report.lower().count('warning')
    rows=re.findall(r'Warning: There (?:is|are) (\d+) unconstrained endpoints?\.\n((?:  \S+\n)+)',report)
    if warnings and (warnings!=1 or len(rows)!=1 or int(rows[0][0])!=len(pins) or set(rows[0][1].split())!=set(pins)):
        raise ValueError('unconstrained endpoint or timing warning')
    matches=re.findall(r'worst slack(?: max)?\s+(-?[\d.]+)',report)
    if len(matches)!=1:raise ValueError('missing worst path')
    slack=float(matches[0])
    if not -100<slack<=2 or ('slack (MET)' if slack>=0 else 'slack (VIOLATED)') not in report:
        raise ValueError('missing timing or inconsistent path')
    return slack

def implement(d,name,top,style='abc',prove=True):
    t=cpu()
    out=run(d,name+'synth',['yosys','-s',name+'.ys'],f'''read_verilog -noautowire {name}.v
synth -top {top} -noabc
{MAPS[style]}
clean
read_liberty -lib -ignore_miss_func cells.lib
check -assert
stat -liberty cells.lib
write_verilog -noattr -noexpr {name}_mapped.v
write_json {name}_mapped.json
''')
    raw=re.findall(r'Chip area for module .*?: ([\d.]+)',out)
    if len(raw)!=1 or 'Area for cell type' in out:raise ValueError('unmapped gates')
    area=float(raw[0])
    if not 0<area<float('inf'):raise ValueError('invalid area')
    pins=constants(json.loads((d/(name+'_mapped.json')).read_text())['modules'][top])
    t1=cpu()
    slack=timing(d,name,top,pins)
    t2=cpu()
    if prove:
        aig(d,name+'_mapped',top,True)
        compare(d,name+'_mapped')
    return dict(area=area,slack=slack,met=slack>=0,constants=pins,cec=prove,
                sha=digest((d/(name+'_mapped.v')).read_bytes()),synth_cpu=round(t1-t,4),
                sta_cpu=round(t2-t1,4),cec_cpu=round(cpu()-t2,4))

def audit(d,source,candidate,top,*,canonical=False,style='abc',replay=True,proof='direct'):
    validate(top)
    if proof not in ('direct','bdd'):raise ValueError('unknown proof mode')
    if style not in MAPS:raise ValueError('mapping')
    d=Path(d)
    t=cpu();start=time.monotonic()
    setup(d)
    spec=unrestricted(source) if canonical else source
    r=dict(verified=False,top=top,source=digest(source),spec=digest(spec),
           candidate=digest(candidate),mapping=style,canonical=canonical,proof=proof)
    try:
        for name,src in [('spec',spec),('original',source),('candidate',candidate)]:
            (d/(name+'.v')).write_bytes(src)
        check_syntax(spec,canonical)
        check_syntax(candidate,False)
        from dialect import lexical
        if not canonical and lexical(spec)[1]!=lexical(candidate)[1]:
            raise ValueError('timescale mismatch')
        original=frontend(d,'spec',top)
        rewritten=frontend(d,'candidate',top)
        if original!=rewritten:raise ValueError('interface mismatch')
        check_protected(d,'spec',top,original,canonical)
        check_protected(d,'candidate',top,rewritten,canonical)
        r['interface']=original
        from procedural import translation
        drivers=translation(spec)
        if drivers:
            from structured import prove
            r['process']=prove(d,top,drivers,original)
        if proof=='direct':
            for key in ('spec','candidate'):all_defined(d,key,top,original)
            r['all_outputs_defined']=True
        aig(d,'spec',top)
        r['front_cpu']=round(cpu()-t,4)
        r['original_impl']=implement(d,'original',top,style,prove=proof=='direct')
        r['result_impl']=implement(d,'candidate',top,prove=proof=='direct')
        a,b=r['original_impl'],r['result_impl']
        if a['constants']!=b['constants']:raise ValueError('constant outputs changed')
        sat_proof,eqy_proof=source_sat,eqy
        if proof=='bdd':
            import certbdd
            certbdd.prove(d,top,original,r)
            sat_proof,eqy_proof=certbdd.sat,certbdd.eqy
        ts=cpu()
        sat_proof(d,top)
        r['sat']=True
        r['sat_cpu']=round(cpu()-ts,4)
        if replay:
            ts=cpu()
            eqy_proof(d,top)
            r['eqy']=True
            r['eqy_cpu']=round(cpu()-ts,4)
            from simulate import differential
            ts=cpu()
            r["simulation"]=differential(d,top,original)
            r["sim_cpu"]=round(cpu()-ts,4)
        r['verified']=True
        r['timing_rescue']=not a['met'] and b['met']
        r['eligible']=b['met'] and a['met'] and b['area']<a['area']
    except Exception as e:
        r['error']=type(e).__name__+' '+str(e)[:160]
    r['cpu']=round(cpu()-t,3);r['wall']=round(time.monotonic()-start,3)
    write(d/'audit.json',r)
    return r
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('candidate',type=Path)
    parser.add_argument('top')
    parser.add_argument('destination',type=Path)
    parser.add_argument('--canonical',action='store_true')
    parser.add_argument('--proof',choices=('direct','bdd'),default='direct')
    a=parser.parse_args()
    print(json.dumps(audit(a.destination,a.source.read_bytes(),a.candidate.read_bytes(),a.top,canonical=a.canonical,proof=a.proof)))
