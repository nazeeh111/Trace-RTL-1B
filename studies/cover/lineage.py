"""Reconstruct the exact synthetic training graphs consumed by the cover studies.

The manifest contains identifiers, generator variants, graph digests and
split decisions. It carries no source or cell library. Missing measurements
fail reconstruction. Extra observations in a fresh run cannot alter a split.
"""
from actions import check, Path, zlib, json, hashlib, sqlite3, LIB_HASH
from collect import Task, init, fingerprint, sha
import argparse
import gzip


def description(row):
    # Only POST graphs and the ordered first three implementations enter
    # the cover experiments. Check the parent as well as every selected peer.
    return dict(variant=row['v'],source=row['digest'],proof=row['proof'],
                graph=sha(json.dumps(row['post'],separators=(',',':')).encode()))


def scan(path):
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
        config=dict(db.execute('select key,value from metadata'))
        check(config==dict(library=LIB_HASH,variants='6',code=fingerprint()),'generator configuration')
        result={}
        for i,root,kind,fold,raw in db.execute(
                'select seed,root,kind,split,record from cases where seed<1200 order by seed'):
            parent=Task(i)
            data=json.loads(zlib.decompress(raw))
            check(parent.split==fold==data['split'] and parent.kind==kind==data['kind'] and
                  parent.family_id()==root==data['root'] and i==data['seed'],'source identity')
            for s in data['scores']:
                check(sha(parent.render(s['v']).encode())==s['digest'] and
                      s['proof']==('sat' if s['v'] else 'root'),'source variant')
            result[i]=raw
    return config,result


def manifest(path):
    meta,items=scan(path)
    seen=set()
    wanted=[]
    rows=[]
    for i in range(1200):
        task=Task(i)
        root=task.family_id()
        if root not in seen:wanted.append(i)
        seen.add(root)
    check(list(items)==wanted,'incomplete parent roster')
    for i,raw in items.items():
        d=json.loads(zlib.decompress(raw))
        scores=d['scores'][:3]
        usable=bool(scores) and scores[0]['v']==0
        rows.append(dict(index=i,family=d['kind'],group=d['split'],parent=d['root'],
                         usable=usable,inputs=list(map(description,scores)) if usable else []))
    return dict(generator=meta,cases=rows)


def canonical(value):
    return (json.dumps(value,separators=(',',':'),sort_keys=True)+'\n').encode()


def create(path,output):
    data=manifest(path)
    with output.open('xb') as f:
        f.write(gzip.compress(canonical(data),compresslevel=9,mtime=0))
    print(len(data['cases']),sum(r['usable'] for r in data['cases']),sha(output.read_bytes()))


def rebuild(path,file,output):
    check(not output.exists() and file.resolve()!=output.resolve(),'new destination required')
    meta,items=scan(path)
    expected=json.loads(gzip.decompress(file.read_bytes()))
    check(meta==expected['generator'],'wrong configuration')
    work=output.with_suffix('.part')
    check(not work.exists(),'incomplete destination')
    db=init(work)
    db.executemany('insert into metadata values(?,?)',meta.items())
    with db:
        for row in expected['cases']:
            i=row['index']
            d=json.loads(zlib.decompress(items[i]))
            check(row['parent']==d['root'] and row['family']==d['kind'] and row['group']==d['split'],'parent mismatch')
            scores={s['v']:s for s in d['scores']}
            accepted=[]
            for want in row['inputs']:
                check(want['variant'] in scores,'missing variant at seed '+str(i))
                s=scores[want['variant']]
                check(description(s)==want,'graph changed at seed '+str(i))
                accepted.append(s)
            d['scores']=accepted
            db.execute('insert into cases values(?,?,?,?,?,?,?)',(i,d['root'],d['kind'],d['split'],
                       len(accepted),d['seconds'],zlib.compress(canonical(d),3)))
    db.close()
    check(manifest(work)==expected,'reconstruction failure')
    work.replace(output)
    print(len(expected['cases']),'registered synthetic roots reproduced')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('manifest',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.output:rebuild(args.path,args.manifest,args.output)
    else:create(args.path,args.manifest)
