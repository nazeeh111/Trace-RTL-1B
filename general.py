"""Optional small-module resynthesis. Use trusted, standalone Verilog only."""
from flow import *
import tempfile, argparse, resource
from collections import Counter

def inspect_source(src):
    s=src.decode('ascii')
    if len(s)>24000 or re.search(r'[$`#"\\]|\(\*\s*\w|\b(?:posedge|negedge|initial|assignments|assume|assert|cover|restrict|property|specify|inout|tri|force|release|casex|casez|parameter|defparam|localparam|supply0|supply1|wand|wor|tran|clk|clock|rst|rst_n|reset|reset_n|translate_off|full_case|parallel_case|synopsys|synthesis)\b',s,re.I):
        raise ValueError('unsupported construct')
    s=re.sub(r'/\*.*?\*/|//[^\n]*',' ',s,flags=re.S)
    m=re.fullmatch(r'\s*module\s+([a-zA-Z_][a-zA-Z_0-9]*)\s*\(([^;]+)\)\s*;(.+)endmodule\s*',s,re.S)
    if not m or 'input' not in m[2] or 'output' not in m[2] or re.search(r"\bmodule\b|'[sS]?[bodhBODH][a-fA-F0-9_]*[xXzZ?]|[/%%]",m[3]):
        raise ValueError('requires one ANSI module')
    if any(re.search(r'\b'+word+r'\b',m[2]) for word in ['signed','integer','real']):
        raise ValueError('unsupported type')
    return m[1]

def ports(d,base,top):
    run(d,base+'ports',['yosys','-s',base+'ports.ys'],f'''read_verilog -noautowire {base}.v
hierarchy -check -top {top}
proc
opt_clean
check -assert
write_json {base}.json
''')
    mod=json.loads((d/(base+'.json')).read_text())['modules'][top]
    if any(re.search('ff|latch|mem|tribuf|assert|assume|init|any|formal|div|mod|sr$',c['type'],re.I)
           or not c['type'].startswith('$') for c in mod['cells'].values()):
        raise ValueError('state or unsupported cell')
    pins=[(k,v['direction'],len(v['bits'])) for k,v in mod['ports'].items()]
    if any(set(v)-{'direction','bits'} for v in mod['ports'].values()) or any(
        direction not in ('input','output') or not re.fullmatch('[a-zA-Z_][a-zA-Z_0-9]*',k) for k,direction,n in pins):
        raise ValueError('port range or type')
    if not 1<=sum(n for k,t,n in pins if t=='input')<=18 or not 1<=sum(n for k,t,n in pins if t=='output')<=64:
        raise ValueError('outside exhaustive budget')
    return pins

def propose(d,src,method):
    top=inspect_source(src)
    d.mkdir(parents=True)
    (d/'gold.v').write_bytes(src)
    pins=ports(d,'gold',top)
    recipe={'aig':'abc -g AND','simple':'abc -g simple','lut':'abc -lut 4'}[method]
    run(d,'build',['yosys','-s','build.ys'],f'''read_verilog -noautowire gold.v
synth -top {top} -noabc
{recipe}
clean -purge
check -assert
write_verilog -noattr gate.v
''')
    if ports(d,'gate',top)!=pins: raise ValueError('interface changed')
    return top,pins

def prove(d,top):
    log=run(d,'sat',['yosys','-s','proof.ys'],f'''read_verilog gold.v
proc
rename {top} refmod
read_verilog gate.v
proc
rename {top} altmod
miter -equiv -flatten refmod altmod miter
prep -top miter
sat -timeout 10 -prove trigger 0 -show-inputs -show-outputs -dump_json witness.json
''')
    if 'SAT proof finished - no model found: SUCCESS!' not in log:
        raise ValueError('SAT unverified')

def independent(d,top,pins):
    run(d,'eqy',['eqy','-f','check.eqy'],f'''[gold]
read_verilog gold.v
prep -top {top}
[gate]
read_verilog gate.v
prep -top {top}
[collect *]
group *
[strategy proof]
use sat
depth 1
''')
    if not (d/'check/PASS').is_file():raise ValueError('EQY unverified')
    for base in ['gold','gate']:
        s=(d/(base+'.v')).read_text()
        s=re.sub(r'\bmodule\s+'+top+r'\b','module '+base,s,count=1)
        (d/(base+'sim.v')).write_text(s)
    ni,no=[sum(n for k,t,n in pins if t==dr) for dr in ('input','output')]
    tb=f'module tb; reg [{ni-1}:0] stimulus; wire [{no-1}:0] x,y; integer i;\n'
    for mod,out in [('gold','x'),('gate','y')]:
        args=[]
        starts={'input':0,'output':0}
        for k,t,n in pins:
            a=starts[t]
            args.append(('stimulus' if t=='input' else out)+f'[{a+n-1}:{a}]')
            starts[t]+=n
        tb+=f'{mod} inst{out}('+','.join(args)+');\n'
    tb+=f"""initial begin
for(i=0;i<{1<<ni};i=i+1) begin
stimulus=i; #1;
if ((^x === 1'bx) || x !== y) $fatal(1);
end
$display("PASS %d",i);
end
endmodule
"""
    (d/'tb.v').write_text(tb)
    run(d,'compile',['iverilog','-g2012','-s','tb','-o','sim','goldsim.v','gatesim.v','tb.v'])
    if not re.search(r'PASS\s+'+str(1<<ni)+r'\b',run(d,'sim',['vvp','sim'])):raise ValueError('incomplete simulation')
    return 1<<ni

def evaluate(d,src,method,replay=False):
    top,pins=propose(d,src,method)
    prove(d,top)
    for name in ['cells.lib','tech.lef','macro.lef']:
        os.link(d.parent/name,d/name)
    row=dict(method=method,sha=digest((d/'gate.v').read_bytes()),gold=measure(d,'gold',top),gate=measure(d,'gate',top))
    row['gain']=1-row['gate']['area']/row['gold']['area']
    if replay: row['vectors']=independent(d,top,pins)
    return row

def optimize_general(src,out,contract=None,order=('aig','simple')):
    out=Path(out)
    out.mkdir(parents=True)
    (out/'result.v').write_bytes(src)
    r=dict(input_sha=digest(src),accepted=False,attempts=[],gain=0)
    start=time.monotonic()
    try:
        if contract!='binary-2ns': raise ValueError('contract required')
        inspect_source(src)
        if not order or any(m not in ('aig','simple','lut') for m in order):raise ValueError('invalid method')
        setup(out/'trials')
        d=out/'trials'
        for method in order:
            try:
                a=evaluate(d/method,src,method)
            except Exception as e:
                a=dict(method=method,error=str(e))
            r['attempts'].append(a)
            if a.get('error') in ['outside exhaustive budget','state or unsupported cell','port range or type']: break
        best=max(r['attempts'],key=lambda a:a.get('gain',-1))
        if best.get('gain',0)>0:
            copy=evaluate(d/'repeat',src,best['method'],True)
            vectors=copy.pop('vectors')
            if copy!=best: raise ValueError('metrics changed')
            gate=(d/'repeat/gate.v').read_bytes()
            if digest(gate)!=best['sha']: raise ValueError('replay changed')
            (out/'accepted.tmp').write_bytes(gate)
            os.replace(out/'accepted.tmp',out/'result.v')
            r.update(accepted=True,gain=best['gain'],vectors=vectors,best=best)
        else:r['reason']='no verified gain'
    except Exception as e:r['reason']=str(e)
    r['seconds']=time.monotonic()-start
    (out/'report.json').write_text(json.dumps(r,indent=2))
    return r

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--contract')
    p.add_argument('--budget',type=int,choices=[1,2],default=2)
    args=p.parse_args()
    src=args.source.read_bytes()
    try:
        from policy import ranking
        choices=ranking(src)[:args.budget]
    except Exception:
        choices=[]
    print(json.dumps(optimize_general(src,args.out,args.contract,choices),indent=2))
