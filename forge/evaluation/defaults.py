"""Secondary benchmark only. Prove a single fixed default elaboration.

An optimized instance never substitutes for a parameterized source. The
original byte-for-byte screen is the primary public benchmark result.
Nothing here authorizes a new source for the local optimizer.
"""
from proof import (Path,check_syntax,check_protected,frontend,all_defined,run,digest,write,reason,cpu)
from audit import PROTECTED,validate,source_sat,eqy
from dialect import lexical
from simulate import _compare
from lock import verify,REPO
from public_inputs import top_name
import json,sys,re,time,tempfile,argparse

def grammar(src,top):
    validate(top)
    text=lexical(src)[0]
    if len(text)>160000 or top_name(src)!=top or len(re.findall(rb'\bmodule\b',text))!=1:
        raise ValueError('one unambiguous module')
    text=re.sub(rb'\bmodule\s+'+top.encode()+rb'\s*#\s*\(',b'module fixed (',text,count=1)
    # Only a wildcard process may be lowered. Saturating all paths and
    # checking complete definedness are still mandatory after elaboration.
    text=re.sub(rb'\balways\s*@\s*(?:\*|\(\s*\*\s*\))',b' ',text)
    if re.search(rb'(?i)\b(?:always\w*|assume\w*|assert\w*|cover\w*|restrict\w*|initial|final|specify|'
                 rb'posedge|negedge|tri\w*|supply\w*|wor|wand|uwire|defparam|inout|force|release|event|'
                 rb'fork|wait|primitive|rand|alias|tran\w*|bind|casex|casez|time|real|task|disable|'
                 rb'parallel_case|full_case|priority|unique\w*|synthesis|synopsys|pragma)\b'
                 rb'|[\\#@]|\(\*|===|!==|<=|\$(?!(?:signed|unsigned|clog2)\b)'
                 rb"|'\s*s?[bhd]?[0-9a-f_]*[xz?]",text):
        raise ValueError('outside fixed elaboration grammar')

def elaborate(d,src,top):
    grammar(src,top)
    d.mkdir(parents=True)
    (d/'spec.v').write_bytes(src)
    log=run(d,'elaboration',['yosys','-s','elaborate.ys'],f'''read_verilog -noautowire spec.v
hierarchy -check -top {top}
proc
check -assert
write_json spec_front.json
opt
check -assert
write_verilog -noattr candidate.v
''')
    if 'Warning:' in log:raise ValueError('elaboration warning')
    source=json.loads((d/'spec_front.json').read_bytes())['modules']
    if list(source)!=[top]:raise ValueError('hierarchy')
    mod=source[top]
    if mod.get('memories') or len(mod.get('cells',{}))>12000:raise ValueError('storage or size')
    for obj in mod['cells'].values():
        if not re.fullmatch(r'\$(?:and|or|xor|xnor|reduce_and|reduce_or|reduce_xor|reduce_xnor|reduce_bool|'
            'logic_and|logic_or|logic_not|not|pos|neg|add|sub|mul|shl|shr|sshl|sshr|shift|shiftx|'
            'lt|gt|le|ge|eq|ne|mux|pmux|bmux|demux|slice|concat)',obj['type']):
            raise ValueError('unapproved cell before optimization')
    ports=[]
    for name,port in mod['ports'].items():
        if (PROTECTED.search(name) or port['direction'] not in ('input','output') or
            not re.fullmatch(r'[A-Za-z_]\w*',name)):raise ValueError('protected or invalid boundary')
        ports.append((name,port['direction'],len(port['bits']),port.get('signed',0),
                      port.get('offset',0),port.get('upto',0)))
    if sum(q[2] for q in ports)>512:raise ValueError('port capacity')
    check_protected(d,'spec',top,ports)
    out=(d/'candidate.v').read_bytes()
    check_syntax(out,True)
    if frontend(d,'candidate',top)!=ports:raise ValueError('interface changed')
    all_defined(d,'spec',top,ports)
    all_defined(d,'candidate',top,ports)
    source_sat(d,top)
    eqy(d,top)
    sim=_compare(d,top,ports,sum(q[2] for q in ports if q[1]=='input')<=16,52427,4096)
    return out,dict(source=digest(src),top=top,net=digest(out),defaults=mod.get('parameter_default_values',{}),
                    defined=True,simulation=sim,sat=True,eqy=True,ports=ports)

def run_panel(a):
    frozen=verify()['identity']
    raw=json.loads((a.inputs/'cases.json').read_bytes())
    seen=set()
    allowed={(r['file'],r['sha256']) for r in json.loads((REPO/'results/external.json').read_bytes())
             if r['group']=='RTL-OPT'}
    panel=[];report=[]
    a.output.mkdir(parents=True,exist_ok=False)
    for r in raw:
        if r['group']!='RTL-OPT':continue
        key=(Path(r['file']).name,r['sha256'])
        if key not in allowed:raise ValueError('unpinned input')
        allowed.remove(key)
        src=(a.inputs/r['file']).read_bytes()
        if digest(src)!=key[1] or top_name(src)!=r['top']:raise ValueError('source')
        front=json.loads((a.results/r['id']/'front.json').read_bytes())
        if front['design']['sha256']!=key[1]:raise ValueError('raw eligibility')
        row=dict(id=r['id'],sha=key[1],top=r['top'],eligible=False)
        report.append(row)
        if front['status']!='unsupported':
            row['reason']='already on primary panel'
            continue
        t=cpu();w=time.monotonic()
        try:
            with tempfile.TemporaryDirectory(dir=a.output) as folder:
                out,v=elaborate(Path(folder)/'first',src,r['top'])
                other,check=elaborate(Path(folder)/'replay',src,r['top'])
                if out!=other or v!=check:raise ArithmeticError('unstable elaboration')
            if digest(out) in seen:raise ValueError('duplicate instance')
            seen.add(digest(out))
            name=r['id']+'-default'
            (a.output/(name+'.v')).write_bytes(out)
            row.update(eligible=True,first=v,replay=check)
            panel.append(dict(r,id=name,benchmark=True,file=name+'.v',group='RTL-OPT-defaults',sha256=digest(out)))
        except Exception as error:row['reason']=reason(error)
        row.update(cpu=cpu()-t,wall=time.monotonic()-w)
        print(r['id'],row['eligible'],row.get('reason',''),flush=True)
    if allowed:raise ValueError('missing inputs')
    write(a.output/'cases.json',panel)
    write(a.output/'elaboration.json',dict(frozen=frozen,records=report))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('inputs','results','output'):p.add_argument(name,type=Path)
    run_panel(p.parse_args())
