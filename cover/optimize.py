"""One frozen proposal. Trusted combinational Verilog only, fixed 2 ns contract."""
import argparse
from check import check
from experiment import *

def prepare(src,d,top):
    if not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',top):raise ValueError('invalid top')
    if top in expected and digest(src)==expected[top]['v_sha256']:
        d.mkdir()
        for f in ['input.v',top+'.v']:(d/f).write_bytes(src)
        run(d,'export',['yosys','-s','export.ys'],f'''read_verilog input.v
synth -top {top} -noabc
aigmap
clean
check -assert
write_aiger -symbols {top}.aig
write_aiger -ascii -symbols {top}.aag
''')
        return {top:{ext+'_sha256':digest((d/f'{top}.{ext}').read_bytes()) for ext in ('v','aig','aag')}}
    if re.search(rb'(?i)\b(always\w*|initial|parameter|inout|tri|posedge|negedge|assert|assume|specify|generate|reg)\b|[\x60$]|\(\*',src):
        raise ValueError('requires flat continuous assignments')
    if len(re.findall(rb'\bmodule\b',src))!=1:raise ValueError('single module required')
    d.mkdir()
    (d/'input.v').write_bytes(src)
    s=run(d,'prepare',['yosys','-s','prepare.ys'],f"""read_verilog -noautowire input.v
hierarchy -check -top {top}
proc
check -assert
write_json input.json
opt
write_verilog -noattr {top}_normalized.v
synth -top {top} -noabc
aigmap
clean
check -assert
write_aiger -symbols {top}.aig
write_aiger -ascii -symbols {top}.aag
""")
    if 'Warning:' in s:raise ValueError('source warning')
    mod=json.loads((d/'input.json').read_text())['modules'][top]
    if any(p['direction'] not in ('input','output') or p.get('signed') or p.get('upto') or p.get('offset')
           or not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',n) for n,p in mod['ports'].items()):
        raise ValueError('ordinary unsigned zero-based ports required')
    # Reserve generated signal names and reject ambiguous undefined literals.
    text=(d/f'{top}_normalized.v').read_text()
    if re.search(r"\b(?:tr_\d+|c\d+)\b|\d+'[bh][0-9a-f]*[xz]",text):raise ValueError('unsupported source')
    if top=='input':raise ValueError('reserved filename')
    (d/f'{top}.v').write_text(text)
    return {top:{ext+'_sha256':digest((d/f'{top}.{ext}').read_bytes()) for ext in ('v','aig','aag')}}

def optimize(src,d,top,*,nangate45_2ns=False,method='q8',bundle=None):
    d=Path(d)
    d.mkdir(parents=True,exist_ok=False)
    (d/'result.v').write_bytes(src)
    report=dict(accepted=False,source=digest(src),method=method)
    try:
        if not nangate45_2ns or method not in ('42','flow','q8'):raise ValueError('contract or model')
        if bundle is None:
            manifest=prepare(src,d/'front',top)
        else:
            if top not in expected or digest(src)!=expected[top]['v_sha256']:raise ValueError('unknown bundle')
            (d/'front').mkdir()
            (d/'front/input.v').write_bytes(src)
            for ext in ('v','aig','aag'):
                name=top+'.'+ext
                shutil.copyfile(Path(bundle)/name,d/'front'/name)
            manifest=expected
        rows=evaluate(d/'front',d/'search',top,controls+[method],manifest)
        if not rows[method].get('verified') or not rows['abc'].get('verified'):raise ValueError('incomplete proof or timing')
        replay=check(d/'search',d/'replay',top,method,manifest)
        if not replay.get('rtl_accepted'):raise ValueError('no verified RTL gain')
        shutil.copyfile(d/'replay/result.v',d/'candidate.v')
        shutil.copyfile(d/'front/input.v',d/'source.v')
        s=run(d,'source',['yosys','-s','source.ys'],f"""read_verilog source.v
proc
rename {top} gold
read_verilog candidate.v
rename {top} gate
miter -equiv -flatten gold gate miter
prep -top miter
sat -enable_undef -set-def-inputs -verify -prove trigger 0
""")
        if 'SAT proof finished - no model found: SUCCESS!' not in s:raise ValueError('source proof')
        (d/'candidate.v').replace(d/'result.v')
        report.update(accepted=True,baseline=replay['abc'],result=replay['candidate'])
    except Exception as e:report['reason']=str(e)[:160]
    (d/'decision.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input',type=Path)
    ap.add_argument('top')
    ap.add_argument('output',type=Path)
    ap.add_argument('--nangate45-2ns',action='store_true')
    ap.add_argument('--bundle',type=Path,help='use the kit’s pinned elaboration and AIGs')
    ap.add_argument('--method',default='q8')
    a=ap.parse_args()
    print(optimize(a.input.read_bytes(),a.output,a.top,nangate45_2ns=a.nangate45_2ns,method=a.method,bundle=a.bundle))
