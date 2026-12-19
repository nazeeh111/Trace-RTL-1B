"""Independent acceptance. Outputs apply only with their bound implementation."""
from experiment import *
import subprocess
def check(src,d,top,method,manifest=expected):
    rows=json.loads((src/'report.json').read_text())
    if method not in ('42','17','93','flow','q8','scalar'):raise ValueError('policy')
    setup(d)
    for ext in ('v','aig'):
        b=(src/('gold.'+ext)).read_bytes()
        if digest(b)!=manifest[top][ext+'_sha256']:raise ValueError('source mismatch')
        (d/('gold.'+ext)).write_bytes(b)
    (d/'result.v').write_bytes((d/'gold.v').read_bytes())
    if (not rows[method].get('verified') or not rows['abc'].get('verified') or
        rows[method]['area']>=min(r['area'] for key,r in rows.items() if key in controls and r.get('verified'))):
        return {'kept':True}
    for name,file in [('abc','gold'),('candidate',method+'_rtl'),('bound',method)]:
        shutil.copyfile(src/(file+'.v'),d/(name+'.v'))
    run(d,'eqy',['eqy','-f','check.eqy'],f'''[gold]
read_verilog gold.v
prep -top {top}
[gate]
read_verilog candidate.v
prep -top {top}
[collect *]
group *
[strategy proof]
use sat
depth 1
''')
    if not (d/'check/PASS').is_file():raise ValueError('no EQY proof')
    report={}
    for name,key,mapper in [('abc','abc','abc -liberty cells.lib'),('bound',method,None),('candidate',None,'abc -liberty cells.lib')]:
        r=report[name]={}
        try:r.update(measure(d,name,top,mapping=mapper))
        except ValueError as e:
            if str(e)!='incomplete mapping or timing':raise
            inspect(d,name,top,r)
        proof(d,name+'_mapped',top)
        if key and any(rows[key][k]!=r[k] for k in ('area','slack_ns')):raise ValueError('inconsistent replay')
    report['eqy']=True
    report['rtl_accepted']=report['candidate']['area']<min(r['area'] for k,r in rows.items() if k in controls and r.get('verified'))
    report['bound_sha256']=digest((d/'bound_mapped.v').read_bytes())
    (d/'accept.json').write_text(json.dumps(report,indent=2)+'\n')
    if report['rtl_accepted']:shutil.copyfile(d/'candidate.v',d/'result.v')
    return report
if __name__=='__main__':
    print(check(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4]))
