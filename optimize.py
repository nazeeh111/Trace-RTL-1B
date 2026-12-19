"""Fail closed. Only assert the contract for isolated two-state modules."""
import argparse
from flow import *

def optimize(src,out,contract=None,budget=2):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    dest=out/'result.v'
    dest.write_bytes(src)
    report=dict(accepted=False,input_sha256=digest(src),contract=contract,attempts=[])
    t=time.monotonic()
    try:
        n,o=identify(src)
        if contract!='binary-2ns' or budget not in (1,2,3):
            raise ValueError('unsupported constraints or budget')
        from model import rank,load
        weights=Path(__file__).parent/'weights/11-both-q8.npz'
        report['weights_sha256']=digest(weights.read_bytes())
        order=rank(load(weights),src)
        best=None
        for k in order[:budget]:
            d=out/str(k)
            row=trial(d,n,o,k)
            report['attempts'].append(dict(action=k,**row))
            if row['equivalent'] and row['gate']['area']<row['gold']['area']:
                if best is None or row['gate']['area']<best[1]['gate']['area']:
                    best=(k,row)
        if best:
            k,m=best
            d=out/'independent'
            if trial(d,n,o,k)!=m: raise ValueError('replay mismatch')
            recheck(d,n)
            new=(d/'gate.v').read_bytes()
            if new!=candidates(n,o)[k].encode() or (d/'gold.v').read_bytes()!=src:
                raise ValueError('source mismatch')
            report.update(accepted=True,action=k,output_sha256=digest(new),recheck=m)
            (out/'pending').write_bytes(new)
            os.replace(out/'pending',dest)
        else: report['reason']='no verified improvement'
    except Exception as e:
        report.update(accepted=False,reason=str(e))
    report['wall_s']=time.monotonic()-t
    (out/'report.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out')
    p.add_argument('--contract')
    p.add_argument('--budget',type=int,default=2)
    args=p.parse_args()
    print(json.dumps(optimize(args.source.read_bytes(),args.out,args.contract,args.budget),indent=2))
