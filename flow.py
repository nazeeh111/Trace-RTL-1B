"""Fixed contract for unsigned modular arithmetic. Run tools in a fresh directory."""
import hashlib, json, math, os, re, shutil, subprocess, time, signal
from pathlib import Path

LIB_SHA = '8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1'
def digest(b):
    return hashlib.sha256(b).hexdigest()

def rtl(n, expr):
    return f'module top(input [{n-1}:0] a,b,c, output [{n-1}:0] y);\nassign y = {expr};\nendmodule\n'

def candidates(n, op):
    if op=='?':
        return [rtl(n,e) for e in ('b[0] ? a*b : a*c','a*(b[0] ? b : c)','b[0] ? a*c : a*b','c*a')]
    return [rtl(n,e) for e in (f'a*b {op} a*c', f'a*(b {op} c)', f'(c {op} b)*a', 'a*b')]

def identify(src):
    for n in range(2,7):
        for op in '+-?':
            if candidates(n,op)[0].encode()==src:
                return n,op
    raise ValueError('outside fixed contract')

def run(d,name,args,script=None):
    if script is not None:
        (d/args[-1]).write_text(script)
    # ABC and EQY may start workers. Bound the entire tool invocation, even
    # when the parent stops responding. Every timeout fails the check.
    with subprocess.Popen(args,cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          start_new_session=True) as p:
        try:
            output,_=p.communicate(timeout=240)
        except BaseException:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            output,_=p.communicate()
            (d/(name+'.log')).write_bytes(output)
            raise
    (d/(name+'.log')).write_bytes(output)
    if p.returncode:
        raise ValueError(name+' failed')
    return output.decode(errors='replace')

def setup(d):
    d.mkdir(parents=True)
    lib=Path(os.environ['LIB']).read_bytes()
    if digest(lib)!=LIB_SHA:
        raise ValueError('unexpected library')
    (d/'cells.lib').write_bytes(lib)
    for f,h in [("tech","834a79295054cd4209178d1bade67c353863c47bb4b3c22ee38b862b7cec37f2"),("macro","840b01e500826096d1edcc752350834da647fdbf360798f243f8122b52b357c3")]:
        b=Path(os.environ["LIB"]).with_name("NangateOpenCellLibrary."+f+".lef").read_bytes()
        if digest(b)!=h: raise ValueError("LEF mismatch")
        (d/(f+".lef")).write_bytes(b)

def measure(d,name,top='top',*,mapping='abc -liberty cells.lib'):
    steps=f'synth -top {top} -noabc\n{mapping}' if mapping else f'hierarchy -top {top}'
    s=run(d,name,['yosys','-s',name+'.ys'],f"""read_verilog {name}.v
{steps}
clean
read_liberty -lib -ignore_miss_func cells.lib
check -assert
stat -liberty cells.lib
write_verilog -noattr -noexpr {name}_mapped.v
""")
    area=float(re.findall(r"Chip area for module .*?: ([\d.]+)",s)[-1])
    t=run(d,name+'sta',['openroad','-no_init','-threads','1','-exit',name+'.tcl'],f"""read_lef tech.lef
read_lef macro.lef
read_liberty cells.lib
read_verilog {name}_mapped.v
link_design {top}
create_clock -name virtual -period 2.0
set_input_delay -clock virtual 0.1 [all_inputs]
set_output_delay -clock virtual 0.1 [all_outputs]
set_input_transition 0.05 [all_inputs]
set_load 5 [all_outputs]
check_setup -verbose
report_checks -path_delay max -digits 6
report_worst_slack -max -digits 6
""")
    if 'warning' in t.lower() or 'error' in t.lower() or 'slack (MET)' not in t or 'Area for cell type' in s:
        raise ValueError('incomplete mapping or timing')
    slack=float(re.findall(r'worst slack(?: max)?\s+(-?[\d.]+)',t)[-1])
    if not (0<area<math.inf and 0<=slack<=2):
        raise ValueError('invalid metrics')
    return dict(area=area,slack_ns=slack)

def trial(d,n,op,k):
    setup(d)
    vs=candidates(n,op)
    for name,i in [('gold',0),('gate',k)]:
        (d/(name+'.v')).write_text(vs[i])
    s=run(d,'sat',['yosys','-s','proof.ys'],'''read_verilog gold.v
rename top gold
read_verilog gate.v
rename top gate
miter -equiv -flatten gold gate miter
prep -top miter
sat -prove trigger 0 -show-inputs -show-outputs -dump_json witness.json
''')
    if 'SAT proof finished - model found: FAIL!' in s:
        if not (d/'witness.json').is_file():
            raise ValueError('missing witness')
        return {'equivalent':False}
    if 'SAT proof finished - no model found: SUCCESS!' not in s:
        raise ValueError('unknown SAT')
    return dict(equivalent=True,gold=measure(d,'gold'),gate=measure(d,'gate'))

def recheck(d,n):
    run(d,'eqy',['eqy','-f','check.eqy'],'''[gold]
read_verilog gold.v
prep -top top
[gate]
read_verilog gate.v
prep -top top
[strategy simple]
use sat
depth 1
''')
    if not (d/'check/PASS').exists():
        raise ValueError('missing EQY pass')
    for name in ['gold','gate']:
        (d/(name+'sim.v')).write_text((d/(name+'.v')).read_text().replace('module top','module '+name))
    (d/'tb.v').write_text(f"""module tb;
reg [{n-1}:0] a,b,c;
wire [{n-1}:0] x,y;
gold g(a,b,c,x);
gate h(a,b,c,y);
integer i;
initial begin
for(i=0;i<{1<<(3*n)};i=i+1) begin
{{a,b,c}}=i; #1;
if ((^x === 1'bx) || x !== y) $fatal(1);
end
$display("PASS %d",i);
end
endmodule
""")
    run(d,'compile',['iverilog','-g2012','-o','sim','goldsim.v','gatesim.v','tb.v'])
    if 'PASS' not in run(d,'simulation',['vvp','sim']):
        raise ValueError('simulation incomplete')
