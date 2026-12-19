import subprocess,sys,pathlib,json
from pathlib import Path
configs={
'riscv_alu':('riscv',''),
'riscv_decoder':('riscv',''),
'priority_encoder':('verilog-axis','-set WIDTH 64'),
'mor1kx_cache_lru':('mor1kx','-set NUMWAYS 8'),
'mor1kx_decode':('mor1kx',''),
'cc_popcount':('common_cells','-set InputWidth 64'),
'cc_gray_to_binary':('common_cells','-set Width 64')}
def front(name):
    folder,params=configs[name]
    ext='sv' if folder=='common_cells' else 'v'
    source=f'raw/{folder}/{name}.{ext}'
    lines=[f'read_verilog -sv -Iraw/{folder} {source}']
    if params: lines+=[f'chparam {params} {name}']
    return '\n'.join(lines)
def run(name):
    d=Path('designs')
    d.mkdir(exist_ok=True)
    ys=d/(name+'.ys')
    ys.write_text(f'''{front(name)}
hierarchy -check -top {name}
proc
flatten
opt
check -assert
write_verilog -noattr designs/{name}.v
synth -top {name} -noabc
aigmap
clean
check -assert
write_aiger -symbols designs/{name}.aig
write_aiger -ascii -symbols designs/{name}.aag
''')
    p=subprocess.run(['yosys','-q','-s',str(ys)],capture_output=True,text=True,timeout=45)
    print(name,p.returncode, p.stderr[:350],flush=True)
    p.check_returncode()
    if not p.returncode:
        print((d/(name+'.aag')).read_text().splitlines()[0],flush=True)
if __name__=='__main__':
    for name in configs: run(name)
