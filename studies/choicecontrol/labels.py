"""Compact fitting ledger with reconstruction from the synthetic generators."""
import argparse
from collections import Counter
import gzip
from pathlib import Path
import json
from domain import raw, sha, checked, corpus
from mapping import configured, database, packed, unpack
from supervision import version, collect


def specs():
    rows,_ = corpus('fit')
    rows.sort(key=lambda e:(e.index,e.family))
    return rows


def export(files,dest):
    rows = specs()
    blocks = {}
    headers = []
    totals = Counter()
    for path in files:
        db = database(path)
        cfg = configured(db)
        checked(cfg['version']==version(),'recipe changed')
        headers.append(cfg)
        for i,item in db.execute('select idx,item from blocks'):
            row = unpack(item)
            checked(i not in blocks and row['card']==rows[i].card(),'unmatched fit origin')
            vals = []
            for q in row['entries']:
                m = q['metrics']
                vals.append([q['variant'],q['aig'],m])
                totals.update(labels=1,sources=q['variant']<0,failed='area' not in m,
                              late=m.get('slack',0)<0)
            totals.update(construction=row['construction'],mapping=row['batch_cpu']/row['shared'])
            blocks[i] = vals
        db.close()
    checked(set(blocks)==set(range(len(rows))),'incomplete fit export')
    headers.sort(key=lambda d:d['part'])
    checked([h['part'] for h in headers]==list(range(len(headers))),'shards')
    data = raw(dict(headers=headers,totals=dict(totals),
                    records=[blocks[i] for i in range(len(rows))]))
    dest.write_bytes(gzip.compress(data,compresslevel=9,mtime=0))
    print(sha(data),len(blocks),dict(totals))


def restore(source,dest,part):
    data = gzip.decompress(source.read_bytes())
    payload = json.loads(data)
    rows = specs()
    cfg = payload['headers'][part]
    checked(version()==cfg['version'] and cfg['split']==sha(raw([e.card() for e in rows])),
            'generator changed')
    db = database(dest,cfg)
    known = {i for i, in db.execute('select idx from blocks')}
    for i in range(part,len(rows),cfg['shards']):
        _,r = collect(rows[i],cfg['count'])
        if i in known:
            old = unpack(db.execute('select item from blocks where idx=?',(i,)).fetchone()[0])
        else:
            old = None
        for q,(v,h,m) in zip(r['entries'],payload['records'][i],strict=True):
            checked(q['variant']==v and q['aig']==h,'fitting trajectory changed')
            q['metrics'] = m
        if old is not None:
            checked(raw(old['entries'])==raw(r['entries']),'cached fitting program changed')
            continue
        with db:
            db.execute('insert into blocks values(?,?)',(i,packed(r)))
    db.close()
    print('replayed',sha(data),part)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('ledger',type=Path)
    p.add_argument('files',nargs='+',type=Path)
    p.add_argument('--restore',type=int)
    a = p.parse_args()
    if a.restore is None:
        export(a.files,a.ledger)
    else:
        checked(len(a.files)==1,'one reconstructed shard per command')
        restore(a.ledger,a.files[0],a.restore)
