"""Establish a combinational proof boundary before any circuit search.

Run on pinned local benchmark files only. No optimizer ever receives a
netlist unless its generated shell has the same ordered interface and a
fully defined, assumption-free proof against the elaborated module.
"""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cpu'))
from fingerprint import fingerprint

TOOL='b80a8ac6212aa72a196d9d6129cda35f16dbfa799ec61848c46321f845b6b635'
YOSYS='Yosys 0.33 (git sha1 2584903a060)'
MAX_SIZE=1000000
IDENT=re.compile('[a-zA-Z_][a-zA-Z0-9_]*')
UNSAFE=re.compile('ff|sr$|clock|latch|mem|assert|assume|check|cover|any|init|past|tribuf',re.I)
SPECIAL=re.compile('clk|clock|reset|rst|scan_|test_mode|gated_clk',re.I)


def require(ok,note):
    if not ok:raise ValueError(note)


def sha(data):return hashlib.sha256(data).hexdigest()
def raw(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def pretty(obj):return json.dumps(obj,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n'
def read(file):return json.loads(file.read_bytes())


def save(file,obj):
    payload=pretty(obj)
    if file.exists():
        require(not file.is_symlink() and file.read_bytes()==payload,'conflicting receipt')
    else:
        file.parent.mkdir(parents=True,exist_ok=True)
        tmp=file.with_suffix(file.suffix+'.pending')
        tmp.write_bytes(payload)
        tmp.replace(file)


def cpu():return time.process_time()+sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])


def bounds():
    resource.setrlimit(resource.RLIMIT_CPU,(300,302))
    maxbytes=2*1024**3
    resource.setrlimit(resource.RLIMIT_AS,(maxbytes,maxbytes))


def yosys(root,key,script):
    (root/(key+'.ys')).write_text(script)
    try:
        result=subprocess.run(['yosys','-Q','-T','-s',key+'.ys'],cwd=root,
            capture_output=True,timeout=5400,preexec_fn=bounds)
    except subprocess.TimeoutExpired as e:raise ValueError(key+' wall limit') from e
    text=result.stdout+b'\n'+result.stderr
    (root/(key+'.txt')).write_bytes(text)
    require(result.returncode==0,key+(' tool resource limit' if result.returncode<0 else ' tool rejection'))
    return text


def tools(sv2v):
    require(subprocess.check_output(['yosys','-V'],text=True).strip()==YOSYS,'Yosys version')
    path=Path(sv2v).resolve()
    require(path.is_file() and sha(path.read_bytes())==TOOL,'sv2v version')
    return path


def ports(module):
    result=[]
    for key,desc in module['ports'].items():
        require(IDENT.fullmatch(key) and desc['direction'] in ('input','output') and desc['bits'],
                'unsupported interface')
        result.append([key,desc['direction'],len(desc['bits']),desc.get('signed',0),
                       desc.get('offset',0),desc.get('upto',0)])
    require({v[1] for v in result}=={'input','output'},'incomplete interface')
    return result


def screen(module):
    require(not module.get('memories') and not module.get('attributes',{}).get('blackbox'),'memory or black box')
    pins=ports(module)
    for inst in module['cells'].values():
        kind=inst['type']
        require(kind.startswith('$') and not UNSAFE.search(kind),'state, assumption or black box')
    used={k for cell in module['cells'].values() for v in cell['connections'].values() for k in v}
    for name,item in module['ports'].items():
        if not SPECIAL.search(name):continue
        bits=set(item['bits'])
        rest={b for k,u in module['ports'].items() if k!=name for b in u['bits']}
        require(item['direction']=='input' and all(type(b)==int for b in bits) and
                not bits.intersection(rest|used),'connected clock, reset or test port')
    return pins


def prove(root,top,begin,interface):
    outputs=','.join(n for n,d,*_ in interface if d=='output')
    total=yosys(root,'defined',begin+f'''
sat -enable_undef -set-def-inputs -set-any-undef {outputs}
''')
    require(total.count(b'Import any_undef constraint')==1 and
            total.count(b'SAT solving finished - no model found.')==1,'undefined behavior')
    proof=yosys(root,'miter',begin+f'''
rename {top} orig
design -stash original
read_verilog -noautowire shell.v
hierarchy -check -top {top}
proc -norom
check -assert
write_json shell.json
rename {top} normalized
design -copy-from original orig
miter -equiv -flatten orig normalized both
prep -top both
check -assert
sat -enable_undef -set-def-inputs -verify -prove trigger 0
''')
    require(proof.count(b'SAT proof finished - no model found: SUCCESS!')==1,'normalization proof')
    shell=read(root/'shell.json')['modules'][top]
    require(screen(shell)==interface,'port contract changed')


def retain_sign(path,interface):
    """Yosys 0.33 drops the signed flag when serializing packed wires.

    Restore the exact port and accompanying wire declaration, then
    re-elaborate, compare all metadata and prove again. Any change to
    expression sizing that affects an output invalidates the shell.
    """
    if not any(row[3] for row in interface):return
    body=path.read_text()
    for name,direction,width,signed,offset,ascending in interface:
        if not signed:continue
        for kind in (direction,'wire'):
            pattern=(r'(?m)^([ \t]*'+kind+r')([ \t]+(?:\[[^\]\n]+\][ \t]+)?'+
                     re.escape(name)+r'[ \t]*;)')
            body,n=re.subn(pattern,r'\g<1> signed\g<2>',body)
            require(n==1,'unexpected signed declaration')
    path.write_text(body)


def elaborate(root,top,unit='fixed.v',include=()):
    require(IDENT.fullmatch(top) and all(re.fullmatch('[a-zA-Z0-9_/.-]+',v) and
            not v.startswith('/') and '..' not in Path(v).parts for v in [unit,*include]),'source path')
    paths=' '.join('-I'+v for v in include)
    begin=f'''read_verilog -noautowire {paths} {unit}
hierarchy -check -top {top}
proc -norom
flatten
check -assert
'''
    text=yosys(root,'front',begin+f'''
write_json input.json
opt
check -assert
write_verilog -noattr shell.v
''')
    # Yosys can model high impedance as a free choice or simplify it
    # away before SAT. The two-state contract does not support tristates.
    require(not re.search(rb'tri[- ]?state|limited support|ignoring unknown|implicit declaration',
                          text,re.I),'unsupported frontend semantics')
    mod=read(root/'input.json')['modules'][top]
    interface=screen(mod)
    retain_sign(root/'shell.v',interface)
    require((root/'shell.v').stat().st_size<=MAX_SIZE,'normalized source size')
    # Do not concretize an undriven or unknown bit, even in an internal
    # signal. If the shell is unusable, retain the source.
    prove(root,top,begin,interface)
    script=f'''read_verilog -noautowire shell.v
hierarchy -check -top {top}
synth -top {top} -noabc
aigmap
clean
check -assert
write_aiger -ascii -symbols logic.aag
'''
    backend='logic'
    try:
        yosys(root,'fingerprint',script)
    except ValueError:
        # A bounded vector lookup can lower to an internal unknown for
        # unreachable indices. Only retry AIG serialization. Never use
        # the alternate logic for optimization or as a behavioral spec.
        failure=(root/'fingerprint.txt').read_bytes()
        if b"ERROR: Design contains 'x' or 'z' bits." not in failure:raise
        backend='mapped'
        alternate=script.replace(' -noabc','')+'write_verilog -noattr signature.v\n'
        yosys(root,'mapped_signature',alternate)
        result=yosys(root,'signature_proof',begin+f'''
rename {top} orig
design -stash original
read_verilog -noautowire signature.v
hierarchy -check -top {top}
proc -norom
check -assert
write_json signature.json
rename {top} candidate
design -copy-from original orig
miter -equiv -flatten orig candidate both
prep -top both
check -assert
sat -enable_undef -set-def-inputs -verify -prove trigger 0
''')
        require(result.count(b'SAT proof finished - no model found: SUCCESS!')==1,
                'mapped signature not equivalent')
        require(screen(read(root/'signature.json')['modules'][top])==interface,'signature ports')
    aig=(root/'logic.aag').read_text()
    head=aig.splitlines()[0].split()
    require(head[0]=='aag' and len(head)==6 and head[3]=='0','sequential or invalid AIG')
    i,o,ands=map(int,(head[2],head[4],head[5]))
    require([sum(x[2] for x in interface if x[1]==direction) for direction in ('input','output')]==[i,o],
            'port count')
    return dict(top=top,interface=interface,sha256=sha((root/'shell.v').read_bytes()),input_bits=i,
                output_bits=o,aig_and=ands,signature=fingerprint(aig),fingerprint_flow=backend,defined=True,sat=True)


def test():
    valid=[
        "module q(input [4:0] a,b, output [4:0] y);assign y=a+b;endmodule",
        "module q(input signed [4:1] x,input [0:3] y,output signed [5:2] z); assign z=x|y;endmodule",
        "module q(input [3:0] a,output [3:0] z,input [3:0] b);assign z=a^b;endmodule",
        "module q(input clk,input [7:0] a,b, output [7:0] y);assign y=a-b;endmodule",
        "module c(input x,y,output z);assign z=x&y;endmodule\nmodule q(input a,b,output x);c u(a,b,x);endmodule"
    ]
    reject=[
        "module q(input a,clk,output reg y);always @(posedge clk) y<=a;endmodule",
        "module q(input a,b,output reg y);always @* if (b) y=a;endmodule",
        "module q(input a,b,output y);assign y=a?b:1'bx;endmodule",
        "module q(input a,b,output y);assign y=a?b:1'bz;endmodule",
        "module q(input reset,a,output y);assign y=reset?a:0;endmodule",
        "module q(input clk,output y);assign y=clk;endmodule",
        "module q(input a,b,output y);wire w;assign y=w?b:a;endmodule",
        "module q(input a,b,output y);always @* assume(a);assign y=a&b;endmodule",
        "module q(input a,output y);assign y=a&missing;endmodule"
    ]
    for j,src in enumerate(valid+reject):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'fixed.v').write_text(src)
            try:rec=elaborate(root,'q')
            except ValueError as exc:
                if j<len(valid):
                    for name in root.glob('*.txt'):print(name.name,name.read_text()[-302:])
                    raise
                print('rejected',j,str(exc))
                continue
            require(j<len(valid),'accepted tamper test '+str(j))
            print('passed',j,rec['interface'])
            if j==0:
                f=root/'shell.v'
                f.write_text(f.read_text().replace('+','-'))
                try:
                    prove(root,'q','read_verilog -noautowire fixed.v\nhierarchy -check -top q\nproc -norom\nflatten\ncheck -assert\n',rec['interface'])
                except ValueError as e:
                    require('miter' in str(e),'wrong failure')
                    log=(root/'miter.txt').read_bytes()
                    require(b'proof did fail' in log or b'proof failed' in log,'wrong rejection')
                else:raise AssertionError('changed function')
    print('passed',len(valid),'rejected',len(reject)+1)


if __name__=='__main__':test()
