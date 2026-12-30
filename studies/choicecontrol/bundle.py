"""Declare the source files and weights needed for isolated policy inference.

The checkout is the source of the files. A fresh optional destination gets
only the listed bytes in their original relative paths. Build cover.so in
that tree separately. No training observations or benchmark data are used.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = HERE.relative_to(ROOT)
FORGE = (
    'Makefile', 'agent/graph.py', 'relation/specification.py',
    'credit/ledger.py', 'credit/representation.py',
    'collect.py', 'synthetic.py', 'phase/virtual.py', 'phase/cover.cpp',
)
WRITER = (
    'infer', 'writer_tools', 'domain', 'hand', 'responses', 'rewrite', 'hidden',
    'advantages', 'contrasts', 'price', 'opportunity', 'runtime',
    'design', 'experiments', 'single',
)
DEFAULT = ('learned','hand','nearest','wide')


def digest(blob):
    return sha256(blob).hexdigest()


def manifest(arms=DEFAULT,results=HERE/'results'):
    cfg = json.loads((results/'lock.json').read_bytes())
    data = {Path('forge')/k:ROOT/'forge'/k for k in FORGE}
    data[Path('LICENSE')] = ROOT/'LICENSE'
    data.update({STUDY/f'{k}.py':HERE/f'{k}.py' for k in WRITER})
    data[STUDY/'results/lock.json'] = results/'lock.json'
    for arm in arms:
        recipe = cfg['recipes'][arm]
        if recipe.get('kind')!='single' or 'estimate' in recipe or 'cone' in recipe:
            raise ValueError('only single-deviation policies are bundled')
        name = recipe.get('model')
        if name is None:
            continue
        if not name.replace('-','').isalnum() or not name.startswith(('pair-','query-')):
            raise ValueError('unsupported model')
        rel = Path('models')/name/'price.npz'
        if digest((results/rel).read_bytes())!=cfg['models'][name]:
            raise ValueError('weight mismatch')
        data[STUDY/'results'/rel] = results/rel
    files = {str(k):digest(path.read_bytes()) for k,path in sorted(data.items())}
    record = dict(arms=list(arms),library=cfg['technology']['library'],files=files,
                  bytes=sum(path.stat().st_size for path in data.values()),
                  build=['make','-C','forge','phase/cover.so'])
    return record,data


def copy(data,files,target):
    target.mkdir(parents=True,exist_ok=False)
    for rel,path in data.items():
        out = target/rel
        out.parent.mkdir(parents=True,exist_ok=True)
        blob = path.read_bytes()
        if digest(blob)!=files[str(rel)]:
            raise ValueError('changed input')
        out.write_bytes(blob)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=HERE/'results')
    p.add_argument('--arms',nargs='+',default=DEFAULT)
    p.add_argument('--check',type=Path,help='compare with an existing JSON manifest')
    p.add_argument('--copy',type=Path,help='new directory for the listed files')
    args = p.parse_args()
    payload,paths = manifest(args.arms,args.results)
    if args.check and json.loads(args.check.read_bytes())!=payload:
        raise ValueError('bundle changed')
    if args.copy:
        copy(paths,payload['files'],args.copy)
    print(json.dumps(payload,sort_keys=True,indent=2))
