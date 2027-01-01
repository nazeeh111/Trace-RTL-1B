"""Recompute numerical predictions before reading any route outcomes.

The extraction option is for the original training archive. Ordinary
replay uses the published tensors, checkpoints and outcome receipts.
It does not run physical design again.
"""
from native_audit import (order,check,pack,score,ORDER,RECORD,sha,Path,
        sqlite3,json,zlib,gzip,argparse)
from contextlib import closing
from types import SimpleNamespace
import tempfile,io
import numpy as np

FIELDS=('x','base','score','identity')
FILE=ORDER.with_name('grid-inputs.npz')
EXPECTED='802e72e1444bc7b9468a0e7d2a1dd16a5154dd17bc80789c573a7cced7d786f4'


def extract(path):
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as c:
        head=c.execute('select settings from meta where idx=0').fetchone()[0]
        items=dict(header=np.frombuffer(pack(json.loads(head)),dtype=np.uint8))
        for r in order()['cohort']:
            out=c.execute('select parent,family,body from examples where idx=?',(r['idx'],)).fetchone()
            check(list(out[:2])==[r['parent'],r['family']],'source')
            with np.load(io.BytesIO(out[2]),allow_pickle=False) as f:
                for field in FIELDS:items[field+str(r['idx'])]=f[field][:8]
    if FILE.exists():
        with np.load(FILE,allow_pickle=False) as f:
            check(set(f)==set(items) and all(np.array_equal(f[k],v) for k,v in items.items()),'features')
    else:np.savez_compressed(FILE,**items)


def inputs(path):
    with np.load(FILE,allow_pickle=False) as data,closing(sqlite3.connect(path)) as c:
        c.executescript('create table meta(idx int primary key,settings blob);'
                    'create table examples(idx int primary key,parent text,family text,body blob);')
        c.execute('insert into meta values(0,?)',(data['header'].tobytes(),))
        seen={'header'}
        for r in order()['cohort']:
            j=r['idx']
            f=io.BytesIO()
            items={k:data[k+str(j)] for k in FIELDS}
            seen.update(k+str(j) for k in FIELDS)
            check([v.tobytes().hex() for v in items['identity']]==r['graphs'],'wrong input graph')
            np.savez(f,**items)
            c.execute('insert into examples values(?,?,?,?)',(j,r['parent'],r['family'],f.getvalue()))
        check(set(data)==seen,'unexpected input field')
        c.commit()


def outcomes(path):
    blob=json.loads(gzip.decompress(RECORD.read_bytes()))
    with closing(sqlite3.connect(path)) as c:
        c.executescript('create table header(idx int primary key,config blob);'
                'create table vertices(parent text,graph text,trial int,payload blob,'
                'primary key(parent,graph,trial));')
        c.execute('insert into header values(0,?)',(pack(blob['header']),))
        for r,group in zip(order()['cohort'],blob['rows'],strict=True):
            for v in group:
                c.execute('insert into vertices values(?,?,0,?)',
                          (r['parent'],v['graph'],zlib.compress(pack(v))))
        c.commit()
    return blob


def run(a):
    if a.extract:extract(a.extract)
    from afterward import decide
    with tempfile.TemporaryDirectory() as work:
        w=Path(work)
        plan=SimpleNamespace(input=w/'data',weights=ORDER.parent/'ref94',plan=ORDER,
                             seal=True,routes=None,out=None)
        inputs(plan.input)
        decide(plan)
        plan.seal=False
        plan.routes=w/'outcomes'
        plan.out=w/'replay.json'
        blob=outcomes(plan.routes)
        decide(plan)
        result=score(blob,json.loads(plan.out.read_bytes()))
        check(sha(pack(result))==EXPECTED,'audit drift')
        print('summary',EXPECTED,flush=True)
        if a.output:
            with a.output.open('xb') as f:f.write(json.dumps(result,sort_keys=True,indent=2).encode()+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('output','extract'):p.add_argument('--'+key,type=Path)
    run(p.parse_args())
