"""Freeze the local source closure and every deployed inference byte.

The local manifest has no training data, labels, caches or optimizer
states. It assumes the repository's pinned dependency stack. The optional
runtime check additionally records the existing repository dependencies
imported in a new process on one training example.
"""
import argparse
import ast
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def raw(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def facts(path):
    b = path.read_bytes()
    return dict(bytes=len(b),sha256=digest(b))


def source_closure(kind):
    """Walk local imports of the selected backend and the public wrapper."""
    trial = 'journey_trial' if kind=='delayed' else 'block_trial'
    skip = 'block_trial' if kind=='delayed' else 'journey_trial'
    todo = [trial,'portable_writer']
    files = set()
    while todo:
        tag = todo.pop()
        path = HERE/(tag+'.py')
        if path in files or not path.is_file() or tag==skip:
            continue
        files.add(path)
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and node.module:
                todo.append(node.module.split('.')[0])
            if isinstance(node,ast.Import):
                todo.extend(v.name.split('.')[0] for v in node.names)
    return files


def freeze(kind):
    import portable_writer
    weights = HERE/('writer-'+kind)
    info = portable_writer.verify(weights)
    require(info['kind']==kind, 'different writer')
    files = source_closure(kind)
    files.update(weights/f for f in info['files'])
    files.add(weights/'writer.json')
    names = {str(f.relative_to(REPO)):facts(f) for f in sorted(files)}
    return dict(kind=kind,format=1,files=names)


def observe(kind,book):
    """Trace a real proposal without opening a measurement archive."""
    row = json.loads(gzip.decompress(book.read_bytes()))['parts']['train'][3201]
    local = freeze(kind)
    seen = set()
    def inspect(event,args):
        if event not in ('open','ctypes.dlopen') or not args or not isinstance(args[0],str):
            return
        candidate = Path(args[0])
        if not candidate.is_absolute():
            candidate = Path.cwd()/candidate
        if candidate.is_relative_to(REPO) and '__pycache__' not in candidate.parts:
            seen.add(candidate)
    sys.addaudithook(inspect)
    from portable_writer import Constructor
    client = Constructor(HERE/('writer-'+kind))
    from collect_spans import restore
    result = client.propose(restore(row),row['width'])
    texts = result.verilog('delayed' if kind=='delayed' else 'portfolio_set')
    for obj in list(sys.modules.values()):
        location = getattr(obj,'__file__',None)
        if location:
            path = Path(location)
            if path.is_absolute() and path.is_relative_to(REPO):
                seen.add(path)
    seen.discard(Path(__file__).resolve())
    observations = {str(f.relative_to(REPO)):facts(f) for f in sorted(seen) if f.is_file()}
    retained = set(local['files'])
    used = {f for f in observations if f.startswith('studies/intervals/')}
    require(not used-retained, 'extra local inference dependencies '+str(sorted(used-retained)))
    return dict(kind=kind,format=1,source_manifest=digest(raw(local)+b'\n'),
                parents=1,index=3201,seal=result.plan['seal'],rtl=list(map(digest,texts)),
                dependencies={f:v for f,v in observations.items() if f not in retained})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=('grouped','delayed'))
    p.add_argument('--runtime',type=Path,help='public synthetic bank for tracing index 3201')
    p.add_argument('--out',type=Path)
    p.add_argument('--check',type=Path)
    a = p.parse_args()
    data = observe(a.kind,a.runtime) if a.runtime is not None else freeze(a.kind)
    b = raw(data)+b'\n'
    if a.check:
        require(a.check.read_bytes()==b, 'different allowlist')
    if a.out:
        a.out.write_bytes(b)
    entries = data.get('files',data.get('dependencies'))
    print(a.kind,len(entries),'files',sum(v['bytes'] for v in entries.values()),
          'bytes',digest(b),flush=True)


if __name__=='__main__':
    main()
