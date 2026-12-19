"""Apply the frozen policy to an exact generated input with the pinned flow."""
from learn import *
from flow import digest

def optimize(src,dst,*,nangate45_2ns=False):
    dst.mkdir(parents=True,exist_ok=False)
    out=dst/'result.v'
    out.write_bytes(src)
    report={'accepted':False,'input_sha256':digest(src)}
    try:
        if not nangate45_2ns:raise ValueError('missing contract')
        matching=[(n,o) for n,o in TEST if construct(n,o).encode()==src]
        if len(matching)!=1:raise ValueError('outside fixed combinational contract')
        n,o=matching[0]
        weight=Path(__file__).with_name('prefix.npz')
        report['weights_sha256']=digest(weight.read_bytes())
        if report['weights_sha256']!=json.loads(weight.with_name('frozen.json').read_text())['weights']:
            raise ValueError('weight digest mismatch')
        p=choose(n,o,dict(np.load(weight)))['neural']
        chosen=construct(n,o,p).encode()
        report['candidate_sha256']=digest(chosen)
        for stage in ['first','recheck']:
            d=dst/stage
            setup(d)
            (d/'gold.v').write_bytes(src)
            (d/'gate.v').write_bytes(chosen)
            if stage=='first':
                msg=run(d,'sat',['yosys','-s','proof.ys'],'''read_verilog gold.v
rename top gold
read_verilog gate.v
rename top gate
miter -equiv -flatten gold gate miter
prep -top miter
sat -verify -prove trigger 0 -show-inputs -show-outputs
''')
                if 'SAT proof finished - no model found: SUCCESS!' not in msg:raise ValueError('SAT failed')
                report['sat']=True
            else:
                run(d,'eqy',['eqy','-f','check.eqy'],'''[gold]
read_verilog gold.v
prep -top top
[gate]
read_verilog gate.v
prep -top top
[collect *]
group *
[strategy proof]
use sat
depth 1
''')
                if not (d/'check/PASS').is_file():raise ValueError('EQY failed')
                report['eqy']=True
            m={name:measure(d,name) for name in ['gold','gate']}
            report[stage]=m
            if m['gate']['area']>=m['gold']['area']:raise ValueError('no strict area improvement')
        if report['first']!=report['recheck']:raise ValueError('measurements disagree')
        tmp=dst/'new.v'
        tmp.write_bytes(chosen)
        tmp.replace(out)
        report['accepted']=True
    except Exception as e:report['reason']=str(e)
    report['output_sha256']=digest(out.read_bytes())
    (dst/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('src',type=Path)
    ap.add_argument('dst',type=Path)
    ap.add_argument('--nangate45-2ns',action='store_true')
    args=ap.parse_args()
    print(json.dumps(optimize(args.src.read_bytes(),args.dst,nangate45_2ns=args.nangate45_2ns),indent=2))
