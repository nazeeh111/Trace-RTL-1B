"""Write and verify a pre-evaluation commitment, without enumerating any input."""
from pathlib import Path
import hashlib,sys,json,shutil,os,platform,argparse
HERE=Path(__file__).resolve().parent
F=HERE.parent
REPO=F.parent
sys.path.insert(0,str(F))
from optimize import CONTRACT,LIB_SHA
from audit import MAPS
SCHEDULE=HERE/'programs.json'
SEAL=HERE/'freeze.json'
PROPOSAL_CPU=180.
ATTEMPTS=3

def digest(b):return hashlib.sha256(b).hexdigest()
def h(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def encode(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def manifest():
    files=[REPO/'flow.py',REPO/'parity/route.tcl',F/'agent/results.jsonl',F/'Makefile',SCHEDULE]
    files.extend(p for p in F.rglob('*') if p.is_file() and p.suffix in {
        '.py','.cpp','.tcl','.safetensors','.h','.sh'} and 'results' not in p.relative_to(F).parts)
    inventory={str(p.relative_to(REPO)):h(p) for p in sorted(files)}
    recipe=dict(implementation='abc',references=list(MAPS),contract=CONTRACT,library=LIB_SHA,
                max_proposals=ATTEMPTS,proposal_cpu=PROPOSAL_CPU,feedback='verified or failure',
                algorithm_files=inventory,plans=json.loads(SCHEDULE.read_text()))
    for name,entries in recipe['plans'].items():
        if not name.replace('-','').isalnum() or not 1<=len(entries)<=ATTEMPTS:raise ValueError('invalid plan')
        for cfg in entries:
            for role in ('guard','pair','price','word','judge'):
                key=cfg.get(role,'none').split(':')[-1]
                if key in ('none','fold','entropy','random','analytic','uniform','virtual','unit','typed','contract','nodes'):continue
                if 'forge/weights/'+key+'.safetensors' not in inventory:raise ValueError('missing weights '+key)
    return dict(identity=digest(encode(recipe)),recipe=recipe)

def verify():
    original=json.loads(SEAL.read_text())
    current=manifest()
    if original!=current:raise ValueError('algorithm or checkpoint changed')
    return current

def environment():
    from importlib.metadata import version
    tools={k:h(shutil.which(k)) for k in ['yosys','yosys-abc','openroad','eqy','iverilog','vvp']}
    native={str(f.relative_to(REPO)):h(f) for f in sorted(F.rglob('*.so'))}
    return dict(programs=tools,native=native,python=platform.python_version(),
                packages={n:version(n) for n in ['torch','numpy','python-sat','safetensors']},
                threads=1,gpu_seconds=0)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',action='store_true')
    args=p.parse_args()
    if args.freeze:
        value=manifest()
        with SEAL.open('x') as f:json.dump(value,f,sort_keys=True,indent=2);f.write('\n')
    print(verify()['identity'])
