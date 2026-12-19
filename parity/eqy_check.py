"""Additional raw SystemVerilog EQY check on compact designs."""
from evaluate import *
def eqy_check(path):
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        text=path.read_text();top,n,m=parse(text)
        gate=generate(text,'full-11')[0]
        (d/'gold.sv').write_text(text)
        (d/'gate.sv').write_text(gate)
        s=run(d,'eqy',['eqy','-f','check.eqy'],f"""[gold]
read_verilog -sv gold.sv
prep -top {top}
[gate]
read_verilog -sv gate.sv
prep -top {top}
[collect *]
group *
[strategy proof]
use sat
depth 1
""")
        if not (d/'check/PASS').exists():raise ValueError('missing PASS')
        return dict(source=digest(text.encode()),gate=digest(gate.encode()),partitions=(d/'check/partition.list').read_text(),status='PASS')
if __name__=='__main__':
    result={}
    for file in sys.argv[1:]:
        try:result[Path(file).name]=eqy_check(Path(file))
        except Exception as exc:result[Path(file).name]=dict(error=str(exc))
        Path('eqy-results.json').write_text(json.dumps(result,indent=2))
        print(file,result[Path(file).name].get('status','failed'),flush=True)
