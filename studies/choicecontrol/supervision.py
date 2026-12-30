"""Collect mapped training costs for verified assignments of partial wires."""
import argparse
from collections import Counter
from domain import Path, checked, shannon, evaluate, corpus, cpu, raw, sha, resource
from hand import Grammar, population
from mapping import signature, platform, database, measured, packed


def version():
    return signature(('domain.py','rewrite.py','hand.py','mapping.py','supervision.py'))


def collect(sample,count):
    g = Grammar(sample.n,sample.out)
    ref = shannon(sample.n,sample.out)
    checked(evaluate(ref)==sample.out,'invalid reference')
    proposals = list(population(g,count,sample.key))
    circuits = [ref]+[h for h,r in proposals]
    links = [dict(variant=-1)]+[r for h,r in proposals]
    for graph,x in zip(circuits,links,strict=True):
        x.update(aig=sha(graph.binary()),score=graph.score())
    return circuits,dict(card=sample.card(),entries=links)


def run(a):
    start = cpu()
    rows,rejects = corpus('fit')
    # Stripe by family to make the first checks span all generators.
    rows.sort(key=lambda e:(e.index,e.family))
    cfg = dict(version=version(),technology=platform(),count=a.count,
               split=sha(raw([e.card() for e in rows])),rejected=rejects,
               part=a.part,shards=a.shards,batch=a.batch)
    db = database(a.destination,cfg)
    known = {i for i, in db.execute('select idx from blocks')}
    todo = list(range(a.part,len(rows),a.shards))
    tally = Counter()
    print('start',sha(raw(cfg)),len(rows),len(known),flush=True)
    for offset in range(0,len(todo),a.batch):
        ids = todo[offset:offset+a.batch]
        if set(ids)<=known:
            continue
        checked(not set(ids)&known,'partial batch')
        graphs,records = [],[]
        for i in ids:
            before = cpu()
            nets,row = collect(rows[i],a.count)
            row['construction'] = cpu()-before
            records.append(row)
            graphs.extend(nets)
        before = cpu()
        measures = measured(graphs)
        elapsed = cpu()-before
        with db:
            for i,r in zip(ids,records,strict=True):
                entries = r['entries']
                for q,m in zip(entries,measures[:len(entries)],strict=True):
                    q['metrics'] = m
                    tally.update(total=1,failed='area' not in m,late=m.get('slack',1)<0)
                measures = measures[len(entries):]
                r.update(batch_cpu=elapsed,shared=len(ids))
                db.execute('insert into blocks values(?,?)',(i,packed(r)))
        checked(not measures,'extra metrics')
        print(offset+len(ids),ids[-1],round(cpu()-start,3),dict(tally),
              resource.getrusage(0).ru_maxrss,flush=True)
    db.close()


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    for k,v in dict(part=0,shards=2,batch=3,count=12).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
