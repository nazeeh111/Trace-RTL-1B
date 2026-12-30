"""Compute an analytical alternative label on exactly the measured cones."""
import argparse
import gzip
import json
from pathlib import Path
from domain import checked, corpus, raw, sha, cpu
from hand import Grammar
from archive import conventional
from cone_prices import gather, unpack


def complete(source,sources,dest):
    t = cpu()
    rows,_ = corpus('fit')
    rows.sort(key=lambda e:(e.index,e.family))
    bank = gather(sources,rows)
    by_digest = {e.identity:i for i,e in enumerate(rows)}
    data = json.loads(gzip.decompress(source.read_bytes()))
    index = -1
    for x in data['entries']:
        i = by_digest[x['parent']]
        if i!=index:
            index = i
            variants = {q['variant']:{v:tuple(a) for v,a in q['plan']}
                        for q in unpack(bank[i])['entries'] if q['variant']>=0}
        g = Grammar(x['n'],(x['truth'],))
        graph,_ = g.emit(variants[x['variant']])
        checked(sha(graph.binary())==x['aig'],'isolated cone mismatch')
        x['virtual'] = conventional(graph)
    data['analytical_cpu'] = cpu()-t
    encoded = raw(data)
    dest.write_bytes(gzip.compress(encoded,mtime=0))
    print('analytical labels',len(data['entries']),sha(encoded),data['analytical_cpu'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('labels',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('sources',type=Path,nargs='+')
    a = p.parse_args()
    complete(a.labels,a.sources,a.out)
