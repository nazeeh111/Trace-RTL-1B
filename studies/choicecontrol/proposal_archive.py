"""Regenerate graph-level features on the original training witnesses."""
from argparse import ArgumentParser
from pathlib import Path
import resource
from domain import checked,cpu,corpus,sha,raw
from mapping import database,packed,unpack,signature
from archive import representations
from cone_prices import gather
from hand import Grammar
from provisional import describe


def version():
    return sha((signature(('provisional.py','proposal_archive.py'))+representations()).encode())


def extract(e,r):
    checked(e.card()==r['card'] and e.split=='fit','incorrect source')
    g = Grammar(e.n,e.out)
    samples = []
    for entry in r['entries']:
        if entry['variant']==-1:
            continue
        metric = entry['metrics']
        if not metric.get('cec') or metric.get('slack',-1.)<0:
            continue
        graph,_ = g.emit({v:tuple(a) for v,a in entry['plan']})
        checked(sha(graph.binary())==entry['aig'],'wrong training graph')
        x,cover,count = describe(graph)
        samples.append((x,cover,count,metric['area']))
    checked(bool(samples),'empty training parent')
    return dict(origin=e.identity,family=e.family,samples=samples)


def run(a):
    start = cpu()
    rows,_ = corpus('fit')
    rows.sort(key=lambda e:(e.index,e.family))
    data = gather(a.inputs,rows)
    cfg = dict(program=version(),sources=sha(raw([e.card() for e in rows])))
    out = database(a.destination,cfg)
    known = {j for j, in out.execute('select idx from blocks')}
    total = 0
    for i,e in enumerate(rows):
        if i in known:
            continue
        if a.limit and i>=a.limit:
            break
        result = extract(e,unpack(data.pop(i)))
        total += len(result['samples'])
        with out:
            out.execute('insert into blocks values(?,?)',(i,packed(result)))
        if i%20==19:
            print(i+1,total,round(cpu()-start,2),resource.getrusage(0).ru_maxrss,flush=True)
    out.close()
    print('completed',total,round(cpu()-start,3),flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    p.add_argument('inputs',type=Path,nargs='+')
    p.add_argument('--limit',type=int)
    run(p.parse_args())
