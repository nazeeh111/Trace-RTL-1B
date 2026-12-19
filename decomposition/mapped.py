"""Map each group of jointly implemented roots; no use of bank results during training."""
from evaluate import *
from flow import setup,measure,run
import tempfile,concurrent.futures

def bank(n,kind):
    t=Truth(n); fs=[f for _,f in fresh(n)]
    if kind=='truth':
        lines=[f'module top(input [{n-1}:0] x, output [{len(fs)-1}:0] y);']
        for i,f in enumerate(fs):
            lines += [f"localparam [{t.N-1}:0] t{i}={t.N}'h{f:x};",f"assign y[{i}]=t{i}[x];"]
        return {},'\n'.join(lines+['endmodule',''])
    if kind.startswith('dag'):
        r=Roll(t,load(int(kind[3:]),'dag-'),mode='dag').setup()
        out=[r.rec(f)[0] for f in fs]
        assert [r.g.val(v) for v in out]==fs
        return dict(aig=len(r.g.nodes),expanded=r.expanded),r.g.verilog(out)
    if kind.startswith('tree'):
        return synth(t,fs,'net',load(int(kind[4:]),'fresh-'))
    return synth(t,fs,kind)

def task(task):
    n,kind=task
    metrics,s=bank(n,kind)
    row=dict(n=n,kind=kind,**metrics)
    try:
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            d=Path(tmp)/'run'
            setup(d)
            (d/'gold.v').write_text(bank(n,'truth')[1])
            (d/'gate.v').write_text(s)
            proof=run(d,'proof',['yosys','-s','check.ys'],'''read_verilog gold.v
rename top gold
read_verilog gate.v
rename top gate
miter -equiv -flatten gold gate miter
prep -top miter
sat -verify -prove trigger 0
''')
            assert 'SAT proof finished - no model found: SUCCESS!' in proof
            row.update(proven=True,**measure(d,'gate'))
    except Exception as err:row['failed']=type(err).__name__+': '+str(err)
    return row

if __name__=='__main__':
    rows=[]
    start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(2) as exe:
        for row in exe.map(task,[(n,k) for n in (6,7,8) for k in ['truth','support','influence','struct','tree11','dag11','tree23','dag23','tree37','dag37']]):
            print(row,flush=True)
            rows.append(row)
            p=resource.getrusage(resource.RUSAGE_CHILDREN)
            Path('mapped.json').write_text(json.dumps(dict(rows=rows,wall=time.monotonic()-start,cpu=p.ru_utime+p.ru_stime,peak_kib=p.ru_maxrss),indent=2))
