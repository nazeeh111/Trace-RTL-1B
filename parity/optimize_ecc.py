"""Strict CLI. Only exact, pinned, combinational memory ECC modules qualify."""
from evaluate import *
from memory import module
import argparse

def optimize(src,out,contract=None,policy='full-11'):
    out=Path(out)
    out.mkdir(parents=True)
    result=out/'result.sv'
    result.write_bytes(src)
    report=dict(source=digest(src),accepted=False)
    try:
        if contract!='binary-2ns':raise ValueError('contract required')
        known=set(json.loads((ROOT/'sources.json').read_text()).values())
        known.update(json.loads((ROOT/'independent_sources/expected_sha256.json').read_text()).values())
        if digest(src) not in known:
            if len(src)>8192:raise ValueError('unsupported source')
            try:
                canonical=module(*parse(src.decode('ascii')))
            except (TypeError,IndexError,UnicodeError):raise ValueError('unsupported source')
            if canonical.encode()!=src:raise ValueError('noncanonical input')
        if policy not in ('full-11','full-23','full-37','wide-11','arrival','greedy','contain'):
            raise ValueError('invalid policy')
        text=src.decode()
        report['policy']=policy
        for dirname in ['first','repeat']:
            d=out/dirname
            runinfo=assess(d,text,[policy])
            report[dirname]=runinfo
            row=runinfo[policy]
            if row.get('gain',0)<=0:raise ValueError(row.get('error','no reduction'))
            if dirname=='repeat':
                if runinfo['original']!=report['first']['original'] or any(row[k]!=report['first'][policy][k] for k in row if k!='gen_s'):
                    raise ValueError('independent recheck failed')
        gate,meta=generate(text,policy)
        if digest(gate.encode())!=row['sha']: raise ValueError('candidate changed')
        (out/'trajectory.json').write_text(json.dumps(meta,indent=2))
        (out/'pending').write_text(gate)
        os.replace(out/'pending',result)
        report['accepted']=True
    except Exception as exc:report['reason']=str(exc)
    (out/'report.json').write_text(json.dumps(report,indent=2))
    return report
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--policy',default='full-11')
    p.add_argument('--contract')
    a=p.parse_args()
    print(json.dumps(optimize(a.input.read_bytes(),a.out,a.contract,a.policy),indent=2))
