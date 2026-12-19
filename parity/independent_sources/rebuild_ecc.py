"""Reconstruct independent RAM parity benchmarks outside the repository.
Reads fixed upstream revisions. No model, heuristic or learned ranking runs here.
"""
import argparse, hashlib, json, random, re, subprocess, urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parent
# Source path, top module, bits of input and output parity, parameter overrides.
CASES={
 'veer_eh1_dccm': ('Cores-VeeR-EH1/beh_lib.sv','rvecc_encode',32,7,''),
 'veer_el2_icache': ('Cores-VeeR-EL2/beh_lib.sv','rvecc_encode_64',64,7,''),
 'ramb36e2_write': ('XilinxUnisimLibrary/RAMB36E2.v','fn_ecc',64,8,''),
 'a2o_syndrome39': ('a2o/tri_eccgen.v','tri_eccgen',39,7,'#(.REGSIZE(32))'),
 'a2o_syndrome72': ('a2o/tri_eccgen.v','tri_eccgen',72,8,'#(.REGSIZE(64))'),
 'secded_ram8': ('secded_ram/ecc_secded.v','ecc_secded',8,5,'#(.DATA_WIDTH(8))'),
 'secded_ram16': ('secded_ram/ecc_secded.v','ecc_secded',16,6,'#(.DATA_WIDTH(16))')}
def sha(b):return hashlib.sha256(b).hexdigest()
def materialize(offline):
    for key,(url,h) in json.loads((ROOT/'manifest.json').read_text()).items():
        path=Path(key)
        if path.is_absolute() or '..' in path.parts or path.parts[0]!='raw':
            raise ValueError(key)
        if path.is_file():data=path.read_bytes()
        elif offline:raise FileNotFoundError(key)
        else:
            with urllib.request.urlopen(url,timeout=60) as stream:data=stream.read()
        if sha(data)!=h:raise ValueError('Wrong SHA-256 for '+key)
        path.parent.mkdir(exist_ok=True,parents=True)
        if not path.exists():path.write_bytes(data)
def header(name,n,m):
    return f'module {name} (\n  input [{n-1}:0] data_i,\n  output logic [{n+m-1}:0] data_o\n);\n'
def wrap(name,source,top,n,m,args):
    txt=(Path('raw')/source).read_text()
    if top=='fn_ecc':
        assert "localparam encode = 1'b1;" in txt
        prologue=txt[:txt.index('//   ____')]
        fn,=re.findall(r'(?ms)^function \[7:0\] fn_ecc .*?^endfunction',txt)
        return (prologue+header(name,n,m)+fn+'\n'+
                "  assign data_o = {fn_ecc(1'b1,data_i,8'b0),data_i};\nendmodule\n")
    expr,=re.findall(r'(?ms)^module '+re.escape(top)+r'\b.*?^endmodule\b',txt)
    prologue=txt[:txt.index('module ')]
    if top.startswith('rvecc'):prologue=txt[:txt.index('// all flops')] if '// all flops' in txt else '\n'.join(txt.splitlines()[:15])+'\n'
    if top=='tri_eccgen':prologue=txt[:txt.index('`timescale')]
    return (prologue+'\n'+expr+'\n'+header(name,n,m)+
            f'  wire [{m-1}:0] parity;\n  {top} {args} refcell(data_i,parity);\n'+
            '  assign data_o = {parity,data_i};\nendmodule\n')
def invoke(d,args):
    p=subprocess.run(args,cwd=d,capture_output=True,text=True,timeout=60)
    if p.returncode:raise ValueError(str(args)+' '+p.stderr[-1500:]+p.stdout[-500:])
    return p.stdout
def forms(d,name,src,n,m):
    ys=f"""read_verilog -sv {src}
hierarchy -check -top {name}
proc
flatten
opt_clean
check -assert
"""
    if src=='wrap.sv':ys+='write_verilog -noattr native.sv\n'
    ys+='synth -top '+name+' -noabc\ncheck -assert\nwrite_json '+src+'.json\n'
    (d/'run.ys').write_text(ys)
    invoke(d,['yosys','-q','-s','run.ys'])
    mod=json.loads((d/(src+'.json')).read_text())['modules'][name]
    ii,oo=mod['ports'].values()
    assert list(mod['ports'])==['data_i','data_o']
    assert ii['direction']=='input' and oo['direction']=='output'
    assert len(set(ii['bits']))==len(ii['bits'])==n and len(oo['bits'])==n+m
    lut={v:1<<j for j,v in enumerate(ii['bits'])}
    lut.update({'0':0,'1':1<<n})
    cells=list(mod['cells'].values())
    while cells:
        rest=[]
        for cell in cells:
            t=cell['type']
            c=cell['connections']
            if t not in ('$_XOR_','$_NOT_','$_XNOR_') or any(len(x)!=1 for x in c.values()):raise ValueError(t)
            deps=[c['A'][0]]+([] if t=='$_NOT_' else [c['B'][0]])
            y=c['Y'][0]
            if not all(b in lut for b in deps):rest.append(cell);continue
            assert y not in lut and type(y)==int
            val=0 if t=='$_XOR_' else 1<<n
            for b in deps:val ^= lut[b]
            lut[y]=val
        if len(rest)==len(cells):raise ValueError('Undriven or cyclic')
        cells=rest
    bits=[lut[bit] for bit in oo['bits']]
    assert bits[:n]==[1<<j for j in range(n)] and all(0<x<1<<n for x in bits[n:])
    return bits[n:]
def check(name,source,top,n,m,args):
    d=Path('proofs')/name; d.mkdir(exist_ok=True,parents=True)
    wrapper=wrap(name,source,top,n,m,args)
    (d/'wrap.sv').write_text(wrapper)
    masks=forms(d,name,'wrap.sv',n,m)
    assert forms(d,name,'native.sv',n,m)==masks
    norm=header(name,n,m)+'  always_comb begin : p_encode\n'+f'    data_o[{n-1}:0] = data_i;\n'
    for j,x in enumerate(masks):
        norm+=f"    data_o[{n+j}] = ^(data_i & {n}'h{x:x});\n"
    norm+='  end\nendmodule : '+name+'\n'
    (d/'matrix.sv').write_text(norm)
    assert forms(d,name,'matrix.sv',n,m)==masks
    rng=random.Random(36484)
    patterns=list(range(1<<n)) if n<=16 else [0,(1<<n)-1]+[1<<i for i in range(n)]+[rng.getrandbits(n) for _ in range(512)]
    (d/'vectors.hex').write_text(''.join(f'{x:x}\n' for x in patterns))
    tb=f'''module bench;
reg [{n-1}:0] x; wire [{n+m-1}:0] a,b; integer i;
reg [{n-1}:0] vectors[0:{len(patterns)-1}];
{name} dut(x,a); matrix_copy cmp(x,b);
initial begin
$readmemh("vectors.hex",vectors);
for(i=0;i<{len(patterns)};i=i+1)begin
  x=vectors[i]; #1;
  if((^a===1'bx)||a!==b) $fatal(1);
end
$display("PASS %d",i);
end
endmodule
'''
    (d/'test.sv').write_text(norm.replace(name,'matrix_copy')+'\n'+tb)
    invoke(d,['iverilog','-g2012','-s','bench','-o','check','wrap.sv','test.sv'])
    assert re.search(r'PASS\s+'+str(len(patterns))+r'\b',invoke(d,['vvp','check']))
    for folder,src in [('native','native.sv'),('matrices','matrix.sv')]:
        Path(folder).mkdir(exist_ok=True)
        Path(folder,name+'.sv').write_bytes((d/src).read_bytes())
    return {'input':n,'checks':m,'masks':[hex(x) for x in masks],'vectors':len(patterns),
            'wrapper_sha':sha(wrapper.encode()),'native_sha':sha((d/'native.sv').read_bytes()),'matrix_sha':sha(norm.encode())}
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    parser=argparse.ArgumentParser()
    parser.add_argument('--offline',action='store_true')
    materialize(parser.parse_args().offline)
    info={}
    for name,config in CASES.items():
        info[name]=check(name,*config)
        print('PASS',name,info[name]['vectors'],flush=True)
    assert len(set(tuple((r['input'],*r['masks'])) for r in info.values()))==len(info)
    Path('proofs.json').write_text(json.dumps(info,indent=2)+'\n')
    if {k:r['matrix_sha'] for k,r in info.items()}!=json.loads((ROOT/'expected_sha256.json').read_text()):
        raise RuntimeError('An independently extracted parity matrix changed')
