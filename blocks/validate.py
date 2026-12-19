from preprocess import *
import json, re, hashlib
def prove(name):
    d=Path('proofs'); d.mkdir(exist_ok=True)
    ys=d/(name+'.ys')
    ys.write_text(f"""{front(name)}
hierarchy -check -top {name}
proc
flatten
{("opt" if name=="mor1kx_cache_lru" else "")}
check -assert
rename {name} before
read_verilog designs/{name}.v
proc
rename {name} after
miter -equiv -flatten before after miter
prep -top miter
sat -enable_undef -set-def-inputs -prove trigger 0 -verify -show-inputs -show-outputs
""")
    p=subprocess.run(['yosys','-s',str(ys)],capture_output=True,text=True,timeout=120)
    assert 'SAT proof finished - no model found: SUCCESS!' in p.stdout and not p.returncode,(name,p.stdout[-1000:],p.stderr[-400:])
    assert not re.search(r"\d+'[bh][xXzZ]",Path(f'designs/{name}.v').read_text())
    (d/(name+'.txt')).write_text(p.stdout[p.stdout.rfind('Executing SAT pass'):])
    return {ext:hashlib.sha256(Path(f'designs/{name}.{ext}').read_bytes()).hexdigest() for ext in ['v','aag','aig']}
if __name__=='__main__':
    evidence={}
    for n in configs:
        try:
            evidence[n]=prove(n)
            print('PASS',n,flush=True)
        except Exception as ex: print(str(ex),flush=True)
    Path('evidence.json').write_text(json.dumps(evidence,indent=2))
    assert len(evidence)==len(configs)
