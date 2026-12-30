"""Paired intervention labels for one state inside a fixed continuation.

Draw no new specifications. For each fitting origin build one factual
walk and up to six alternate walks. Every alternate shares a prefix
and changes exactly one decision before returning to the same policy.
Only completed, proven circuits go to the physical measurement batch.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import inspect
import json
from pathlib import Path
import resource
from archive import conventional,representations
from contrasts import describe, neighboring, prior, parent
from design import STYLES,proposals,Method
from domain import checked,raw,sha,cpu,corpus
from mapping import measured,database,packed,unpack,configured,platform,signature
from hand import Grammar,Costs
from responses import current_care,roots,render,advance
from runtime import FastObserver

MODE = Method()
SET = (0,0,1,4)
BATCH = 5


def version():
    names = ('contrasts.py','counter_teacher.py','runtime.py')
    text = inspect.getsource(proposals)+representations()+signature(names)
    return sha(text.encode()+raw([asdict(STYLES[q]) for q in SET]))


def complete(obs,style,plan=None,pending=None,collect=False):
    g = obs.g
    if plan is None:
        plan = {}
        pending = roots(g)
    decisions = []
    while pending:
        t = max(pending,key=g.rank)
        care = current_care(g,plan,t)
        actions = proposals(g,pending,t,care,MODE)
        if len(actions)==1:
            a = actions[0]
        else:
            obs.prepare(pending,t)
            costs = [prior(obs,pending,a,style) for a in actions]
            j = min(range(len(actions)),key=costs.__getitem__)
            a = actions[j]
            if collect:
                menu = neighboring(g,pending,t,actions,costs)
                if menu:
                    checked(menu[0]==j,'factual move missing')
                    decisions.append((len(plan),pending,t,care,
                                      [actions[k] for k in menu],[costs[k] for k in menu]))
        plan[t] = a
        pending = advance(g,pending,t,a)
    return plan,decisions


def sample(g,points,key):
    """Prefer an external state, a flexible correction and a borrowed wire."""
    remaining = {}
    for state in points:
        step,pending,t,care,acts,prices = state
        flexible = any(parent(g,t,a)!=t for a in acts)
        borrowed = any(g.norm(h) in pending for a in acts for h in a[1:])
        tags = t in g.goals,flexible,borrowed
        rank = (len(acts),len({a[0] for a in acts}),min(len(g.support(t)),5),
                sha(raw([step,key])))
        remaining[step] = tags,rank,state
    for j in range(3):
        if not remaining:
            break
        chosen = max(remaining,key=lambda k:(remaining[k][0][j],remaining[k][1]))
        yield remaining.pop(chosen)[2]


def construct(e):
    checked(e.split=='fit','fitting parents only')
    g = Grammar(e.n,e.out)
    obs = FastObserver(Costs(g))
    script = SET[int(e.key[:4],16)%len(SET)]
    style = STYLES[script]
    factual,available = complete(obs,style,collect=True)
    snapshots = list(factual.items())
    graphs = {}
    labels = {}
    def add(plan):
        graph = render(g,plan)
        key = sha(graph.binary())
        if key not in graphs:
            graphs[key] = graph
            labels[key] = dict(virtual=conventional(graph),score=graph.score())
        return key
    base = add(factual)
    points = []
    for step,pending,t,care,acts,prices in sample(g,available,e.key):
        checked(snapshots[step]==(t,acts[0]),'factual mismatch')
        obs.prepare(pending,t)
        values,opportunities,scale = describe(obs,pending,t,care,acts,prices,style)
        options = []
        for j,act in enumerate(acts):
            if j:
                prefix = dict(snapshots[:step])
                prefix[t] = act
                corrected,_ = complete(obs,style,prefix,advance(g,pending,t,act))
                key = add(corrected)
            else:
                key = base
            options.append(dict(action=act,aig=key,fee=prices[j],joint=opportunities[j],
                                features=[round(float(v),7) for v in values[j]]))
        points.append(dict(step=step,target=t,care=care,scale=scale,options=options))
    return dict(origin=e.identity,style=script,baseline=base,points=points,labels=labels),graphs


def parents():
    rows,_ = corpus('fit')
    rows.sort(key=lambda e:(e.index,e.family))
    return rows


def run(a):
    rows = parents()
    header = dict(generator=version(),parents=sha(raw([e.card() for e in rows])),
                  technology=platform(),batch=BATCH)
    db = database(a.destination,header)
    known = {i for i, in db.execute('select idx from blocks')}
    t = cpu()
    counts = Counter()
    for i in range(0,len(rows),BATCH):
        if i in known:
            continue
        if a.limit and i>=a.limit:
            break
        prep = cpu()
        batch = []
        graphs = []
        for e in rows[i:i+BATCH]:
            record,library = construct(e)
            graphs.extend(library[k] for k in sorted(library))
            batch.append(record)
            counts.update(parents=1,states=len(record['points']),graphs=len(library))
        elapsed = cpu()-prep
        before = cpu()
        measurements = iter(measured(graphs))
        mapping = cpu()-before
        for record in batch:
            for k in sorted(record['labels']):
                m = next(measurements)
                record['labels'][k]['metrics'] = m
                counts.update(failed='area' not in m,late=m.get('slack',1.)<0.)
        checked(next(measurements,None) is None,'extra observation')
        payload = dict(preparation=elapsed,mapping=mapping,rows=batch)
        with db:
            db.execute('insert into blocks values(?,?)',(i,packed(payload)))
        print(i,dict(counts),round(cpu()-t,2),round(elapsed,3),round(mapping,3),
              resource.getrusage(0).ru_maxrss,flush=True)
    db.close()


def release(dbpath,out):
    rows = parents()
    db = database(dbpath)
    cfg = configured(db)
    checked(cfg['generator']==version(),'generator mismatch')
    chunks = []
    stats = Counter()
    seen = set()
    for i,item in db.execute('select idx,item from blocks order by idx'):
        checked(i==len(chunks),'incomplete prefix')
        payload = unpack(item)
        for r in payload['rows']:
            checked(rows[len(chunks)].identity==r['origin'],'incorrect origin')
            chunks.append(r)
            stats.update(parents=1,states=len(r['points']),graphs=len(r['labels']))
            for k,entry in r['labels'].items():
                checked(k not in seen,'nonunique witness')
                seen.add(k)
                m = entry['metrics']
                stats.update(failed='area' not in m,late=m.get('slack',1.)<0.)
            for point in r['points']:
                alternatives = point['options']
                checked(alternatives[0]['aig']==r['baseline'],'inconsistent factual')
                stats.update(observations=len(alternatives),changes=len(alternatives)-1,
                             distinct=sum(x['aig']!=r['baseline'] for x in alternatives))
        stats.update(preparation=payload['preparation'],mapping=payload['mapping'])
    db.close()
    checked(len(chunks)==len(rows),'missing fitting records')
    data = raw(dict(cfg=cfg,records=chunks,totals=stats))
    out.write_bytes(gzip.compress(data,mtime=0))
    print('complete',sha(data),dict(stats),flush=True)


def verify(path,remap=False):
    data = gzip.decompress(path.read_bytes())
    item = json.loads(data)
    rows = parents()
    header = item['cfg']
    checked(header['generator']==version(),'generator has changed')
    checked(header['parents']==sha(raw([e.card() for e in rows])),'wrong partition')
    checked(len(rows)==len(item['records']),'origin count')
    if remap:
        checked(header['technology']==platform(),'platform mismatch')
    for i in range(0,len(rows),BATCH):
        graphs,observations = [],[]
        for parent,r in zip(rows[i:i+BATCH],item['records'][i:i+BATCH],strict=True):
            reconstructed,bank = construct(parent)
            for key in sorted(bank):
                graphs.append(bank[key])
                observations.append(r['labels'][key].pop('metrics'))
            checked(raw(reconstructed)==raw(r),'counterfactual trajectory changed')
        if remap:
            checked(raw(measured(graphs))==raw(observations),'cost mismatch')
        if i%40==0:
            print(i,flush=True)
    print('audited',sha(data),item['totals'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    p.add_argument('--limit',type=int)
    p.add_argument('--export',type=Path)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--map',action='store_true')
    a = p.parse_args()
    if a.verify:
        verify(a.destination,a.map)
    else:
        run(a)
        if a.export:
            release(a.destination,a.export)
