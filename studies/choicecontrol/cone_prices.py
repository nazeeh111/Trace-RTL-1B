"""Supervise the price of a newly introduced obligation in isolation.

Only command witnesses from the fitting families are eligible. Select
by the witness's pre-map structural price. Neither the main ABC labels
nor the development and transfer folds affect cone selection.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
import gzip
import json
from domain import Graph, checked, corpus, cpu, invariant, raw, sha
from hand import Grammar,PRICE
from mapping import measured, packed, database, unpack, platform, configured, signature
from supervision import version


def reduce_support(t,columns):
    cells = [0]
    for j in columns:
        cells += [q|(1<<j) for q in cells]
    return sum(((t>>x)&1)<<i for i,x in enumerate(cells))


def offers(e,record,seen):
    checked(e.split=='fit' and record['card']==e.card(),'wrong training input')
    g = Grammar(e.n,e.out)
    uses = defaultdict(list)
    for item in record['entries']:
        if item['variant']<0:
            continue
        plan = {t:tuple(a) for t,a in item['plan']}
        for t in plan:
            if len(g.support(t))>=4:
                uses[t].append((item['variant'],plan))
    index = {}
    for t in sorted(uses):
        cols = g.support(t)
        y = reduce_support(t,cols)
        key,_ = invariant(len(cols),(y,))
        if key in seen:
            continue
        index[t] = (key,y)
    # Prioritize a mixture of externally visible and internal obligations.
    # Greedy diversity in support size prevents large roots from filling
    # all available positions.
    pool = sorted(index,key=lambda t:(-len(uses[t]),sha(raw([e.key,t]))))
    used = set()
    for visible in (True,False,True,False):
        candidates = [t for t in pool if index[t][0] not in seen]
        if not candidates:
            return
        t = min(candidates,key=lambda q:((q in g.goals)!=visible,len(g.support(q)) in used))
        key,y = index[t]
        seen.add(key)
        used.add(len(g.support(t)))
        best = None
        for variant,plan in uses[t]:
            single = Grammar(e.n,(t,))
            graph,trace = single.emit(plan)
            price = sum(PRICE[a[0]] for a in trace.values())
            rank = price,graph.score(),variant
            if best is None or rank<best[0]:
                best = rank,graph
        rank,graph = best
        yield graph,dict(parent=e.identity,family=e.family,variant=rank[-1],truth=t,
                         n=e.n,arity=len(g.support(t)),mask=y,key=key,visible=t in g.goals,
                         price=rank[0],aig=sha(graph.binary()),score=graph.score())


def gather(sources,rows):
    bank = {}
    for path in sources:
        db = database(path)
        cfg = configured(db)
        checked(cfg['version']==version() and cfg['split']==sha(raw([e.card() for e in rows])),
                'fitting trajectory version')
        for i,blob in db.execute('select idx,item from blocks'):
            checked(i not in bank,'duplicate origin')
            bank[i] = blob
        db.close()
    checked(set(bank)==set(range(len(rows))),'missing fitting origin')
    return bank


def run(a):
    start = cpu()
    rows,_ = corpus('fit')
    rows.sort(key=lambda e:(e.index,e.family))
    bank = gather(a.sources,rows)
    cfg = dict(signature=signature(('cone_prices.py',)),supervision=version(),platform=platform(),
               selection='minimum structural cone per independently selected signal')
    db = database(a.destination,cfg)
    done = {i:unpack(b) for i,b in db.execute('select idx,item from blocks')}
    seen = set()
    counts = Counter()
    for j in range(0,len(rows),10):
        ids = range(j,j+10)
        if j in done:
            old = done[j]
            for x in old['entries']:
                checked(x['key'] not in seen,'duplicate cone')
                seen.add(x['key'])
            continue
        t = cpu()
        circuits = [item for i in ids for item in offers(rows[i],unpack(bank[i]),seen)]
        prep = cpu()-t
        graphs = [g for g,r in circuits]
        t = cpu()
        metrics = measured(graphs)
        mapping = cpu()-t
        records = []
        for (g,r),m in zip(circuits,metrics,strict=True):
            r['metrics'] = m
            counts.update(cones=1,valid=bool(m.get('cec') and m.get('slack',-1.)>=0))
            records.append(r)
        with db:
            db.execute('insert into blocks values(?,?)',
                       (j,packed(dict(preparation=prep,mapping=mapping,entries=records))))
        print(j,dict(counts),len(seen),round(cpu()-start,3),flush=True)
    db.close()


def report(dbpath):
    db = database(dbpath)
    meta = configured(db)
    all_ = [unpack(v) for v, in db.execute('select item from blocks order by idx')]
    db.close()
    entries = [x for row in all_ for x in row['entries']]
    checked(len({r['key'] for r in entries})==len(entries),'duplicate cone')
    return dict(meta=meta,preparation=sum(x['preparation'] for x in all_),
                mapping=sum(x['mapping'] for x in all_),entries=entries)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    p.add_argument('sources',type=Path,nargs='+')
    p.add_argument('--export',type=Path)
    a = p.parse_args()
    run(a)
    r = report(a.destination)
    if a.export:
        a.export.write_bytes(gzip.compress(raw(r),mtime=0))
    print(len(r['entries']),Counter(x['arity'] for x in r['entries']))
