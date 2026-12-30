"""Observe every reachable state of the two-step TRAIN trees.

The mapping cache is opened read-only. It contributes observations only
after the tree has been fully enumerated and proved. Sibling choices,
including late or expensive outcomes, stay together within one parent.
"""
from journeys import (
    Path, check, describe, material, raw, require, sha, code as grammar,
)
from collect_blocks import (
    Counter, argparse, cpu, db_open, gc, json, library, outcome, read,
    resource, stamp, time, torch, validate, zlib, code as observation,
)
import sqlite3


def code():
    return sha(Path(__file__).read_bytes()+grammar().encode())


def source(path,bank):
    if path is None:
        return None
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    cfg = json.loads(db.execute('select config from header').fetchone()[0])
    require(cfg==dict(engine=observation(),technology=stamp(),data=bank,fold='train',
                      start=3200,end=3456),'foreign cache')
    return db


def prior(db,index,parent,view,pool):
    if db is None:
        return {}
    data = db.execute('select item from attempts where idx=? and parent=? and fold=?',
                      (index,parent,'train')).fetchone()
    require(data is not None,'missing cache donor')
    old = json.loads(zlib.decompress(data[0]))
    require(old['parent']==parent and sha(raw(old['cells']))==old['seal'],
            'unmatched cache receipt')
    nominal = [r for r in old['cells'] if r['ordinal']==0]
    require([r['identity'] for r in nominal]==view['bodies'] and
            [r['plans']['root']['graph'] for r in nominal]==view['roots'],
            'different cell architecture')
    return {h:v for h,v in old['metrics'].items() if h in pool and 'area' in v}


def gather(row,lib,index,cache):
    t = cpu()
    values,bodies,assigned = material(row,lib)
    view,pool = describe(row['width'],bodies,assigned)
    seal = sha(raw(view))
    prep = cpu()-t
    start = cpu()
    nodes = validate(values,row['width'],pool)
    proof = cpu()-start
    start = cpu()
    entries = prior(cache,index,row['digest'],view,pool)
    metrics = outcome({h:pool[h] for h in sorted(pool)},entries)
    require(set(metrics)==set(pool)==set(view['catalog']), 'incomplete rollout')
    return dict(index=index,parent=row['digest'],view=view,seal=seal,symbolic=nodes,
                prep=prep,proof=proof,mapping=cpu()-start,metrics=metrics,
                reused=len(entries),cpu=cpu()-t,peak=resource.getrusage(0).ru_maxrss)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = cpu()
    wall = time.monotonic()
    check()
    bank = read(a.book)
    lib = library()
    data = sha(raw(bank))
    cfg = dict(engine=code(),technology=stamp(),data=data,fold='train',start=3200,end=3456)
    cache = source(a.cache,data)
    db = db_open(a.out,cfg)
    z = Counter()
    print('settings',sha(raw(cfg)),flush=True)
    for i in range(cfg['start']+a.lane,a.until,a.stride):
        row = bank['parts']['train'][i]
        key = row['digest'],'train',i
        if db.execute('select 1 from attempts where parent=?',(key[0],)).fetchone():
            continue
        item = gather(row,lib,i,cache)
        with db:
            db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(item),6)))
        z.update(parents=1,starts=len(item['view']['branches']),graphs=len(item['metrics']),
                 reused=item['reused'],failed=sum('area' not in m for m in item['metrics'].values()))
        print(i,dict(z),round(cpu()-start,3),round(time.monotonic()-wall,3),
              item['peak'],flush=True)
        gc.collect()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--cache',type=Path)
    for k,v in dict(lane=0,stride=1,until=3456).items():
        p.add_argument('--'+k,type=int,default=v)
    a = p.parse_args()
    require(0<=a.lane<a.stride and 3200<a.until<=3456,'collection window')
    run(a)
