"""Reconstruct action states in causal order and store rows for the learner."""
from collections import Counter
from io import BytesIO
import argparse
import sys
import numpy as np
import zlib
from domain import Path, REPO, checked, corpus, cpu, raw, sha, resource, shannon
from hand import Grammar, Costs
from mapping import database, configured, signature, unpack
from supervision import version
from responses import Observer, SIZE, BASE, FAIL, PRICE, LINK, roots, batch_care, advance, replay, render


def conventional(graph):
    folder = str(REPO/'forge/phase')
    if folder not in sys.path:
        sys.path.append(folder)
    from virtual import coverage
    features,_ = coverage(graph)
    return float(features[:,:,0].sum())


def representations():
    return sha((version()+signature(('responses.py','archive.py'))).encode()+
               (REPO/'forge/phase/virtual.py').read_bytes()+
               (REPO/'forge/phase/cover.cpp').read_bytes())


def observations(observer,plan):
    g = observer.g
    pending = roots(g)
    masks = batch_care(g,plan)
    first = {}
    records = []
    fees = {}
    for i,(t,a) in enumerate(plan.items()):
        checked(max(pending,key=g.rank)==t,'instruction order')
        checked(a[0]!=LINK,'nonlocal fit instruction')
        observer.prepare(pending,t)
        care = masks[t]
        row = observer.observation(pending,t,a,care)
        estimate = observer.prior(pending,a)
        entry = [*row,PRICE[a[0]],estimate,0.,int(t in g.goals)]
        records.append(entry)
        fees[t] = PRICE[a[0]]
        updated = advance(g,pending,t,a)
        for x in updated:
            if x not in pending:
                first[x] = t
        pending = updated
    checked(not pending,'unfinished plan')
    # Only the first consumer introduces an obligation. All subsequent
    # users see it already pending. The root budgets partition total cost.
    for t,x in reversed(list(zip(plan,records,strict=True))):
        x[-2] = fees[t]
        if t in first:
            fees[first[t]] += fees[t]
    total = sum(r[-4] for r in records)
    checked(abs(total-sum(r[-2]*r[-1] for r in records))<1e-4,'charge conservation')
    return records


def record(e,row):
    checked(e.split=='fit' and e.card()==row['card'],'wrong source')
    g = Grammar(e.n,e.out)
    obs = Observer(Costs(g))
    examples = []
    entries = []
    seen = set()
    for item in row['entries']:
        if item['variant']==-1:
            checked(sha(shannon(e.n,e.out).binary())==item['aig'],'source replay')
            continue
        # A writer may exactly reconstruct the reference. The reference
        # has no commands and is excluded from all training batches.
        checked(item['aig'] not in seen,'duplicate training witness')
        seen.add(item['aig'])
        plan = replay(g,item['plan'])
        graph = render(g,plan)
        checked(sha(graph.binary())==item['aig'],'program replay')
        m = item['metrics']
        if not m.get('cec') or m.get('slack',-1)<0:
            continue
        rows = observations(obs,plan)
        examples.extend(rows)
        structural = sum(d[-4] for d in rows)
        entries.append((len(rows),item['variant'],m['area'],conventional(graph),structural))
    checked(len(entries)>0,'no training groups')
    archive = BytesIO()
    np.savez(archive,examples=np.asarray(examples,np.float32),entries=np.asarray(entries,np.float32))
    return zlib.compress(archive.getvalue(),2),len(entries),len(examples)


def values(data):
    with np.load(BytesIO(zlib.decompress(data)),allow_pickle=False) as obj:
        return obj['examples'],obj['entries']


def create(a):
    start = cpu()
    bank = database(a.source)
    config = configured(bank)
    rows,_ = corpus('fit')
    rows.sort(key=lambda e:(e.index,e.family))
    checked(config['version']==version() and config['split']==sha(raw([e.card() for e in rows])),
            'fit ledger mismatch')
    db = database(a.destination,dict(source=config,engine=representations()))
    known = {i for i, in db.execute('select idx from blocks')}
    counts = Counter()
    for i,packed in bank.execute('select idx,item from blocks order by idx'):
        if i in known:
            continue
        x = unpack(packed)
        blob,m,k = record(rows[i],x)
        with db:
            db.execute('insert into blocks values(?,?)',(i,blob))
        counts.update(groups=1,programs=m,features=k)
        if counts['groups']%8==0 or counts['groups']<3:
            print(i,dict(counts),round(cpu()-start,3),resource.getrusage(0).ru_maxrss,flush=True)
    bank.close()
    db.close()
    print('done',dict(counts),round(cpu()-start,3),flush=True)


def dataset(sources,max_groups=None):
    bank = {}
    for path in sources:
        db = database(path)
        cfg = configured(db)
        checked(cfg['engine']==representations(),'feature signature mismatch')
        for i,x in db.execute('select idx,item from blocks order by idx'):
            if max_groups is None or i<max_groups:
                checked(i not in bank,'duplicate parent')
                bank[i] = x
        db.close()
    checked(set(bank)==set(range(len(bank))),'incomplete archive')
    groups = []
    rows = []
    entries = []
    for i in range(len(bank)):
        x,r = values(bank.pop(i))
        rows.append(x)
        entries.append(r)
        groups.append(len(r))
    return np.concatenate(rows),np.concatenate(entries),np.array(groups,dtype=np.int64)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    create(p.parse_args())
