"""Elaborate *only* parent designs before generating competing variants."""
from cohorts import render, verify, sha, Path, json
from actions import check, cpu, digest, Graph, HERE
from graph import unpack
from audit import aig
from io import BytesIO
import hashlib
import argparse
import sqlite3
import subprocess
import tempfile
import random
import time
import collections


def signatures(raw):
    buf=BytesIO(raw)
    kind,m,n,l,q,a=buf.readline().split()
    m,n,l,q,a=map(int,(m,n,l,q,a))
    check(kind==b'aig' and n+a==m and n and q and not l,'unexpected state')
    outputs=[int(buf.readline()) for _ in range(q)]
    rng=random.Random(6486)
    full=(1<<512)-1
    values=[0]+[rng.getrandbits(510)*4+1 for _ in range(n)]
    shapes=[b'0']+[b'i']*n
    def val(z):return values[z>>1]^(full if z&1 else 0)
    def shape(z):return bytes([z&1])+shapes[z>>1]
    for j in range(n+1,m+1):
        hi=j*2-unpack(buf)
        lo=hi-unpack(buf)
        check(0<=lo<=hi<2*j,'invalid edge')
        values.append(val(lo)&val(hi))
        shapes.append(hashlib.sha256(b''.join(sorted([shape(lo),shape(hi)]))).digest())
    check(all(0<=v<2*len(values) for v in outputs),'invalid output')
    # Intentionally coarser than isomorphism. An accidental collision
    # rejects a case, never serves as a proof of functional equivalence.
    structure=sha(b''.join(sorted(map(shape,outputs))))
    samples=sha(n.to_bytes(4,'little')+b''.join(sorted(val(x).to_bytes(64,'little') for x in outputs)))
    return dict(structure=structure,samples=samples,nodes=a,inputs=n,outputs=q)


def run(a):
    parents=verify(a.parents)
    stamp=dict(parents=digest(a.parents),algorithm=digest(HERE/'registry.py'),
               parser=digest(HERE.parents[1]/'forge/agent/graph.py'),
               audit=digest(HERE.parents[1]/'forge/audit.py'),
               tool=subprocess.check_output(['yosys','-V'],text=True).strip())
    start=cpu()
    begin=time.monotonic()
    conn=sqlite3.connect(a.output)
    conn.executescript('''create table if not exists config(id integer primary key, value text);
      create table if not exists cases(id integer primary key, root text unique, record text, seconds real);''')
    conn.execute('insert or ignore into config values (0,?)',(json.dumps(stamp),))
    conn.commit()
    check(json.loads(conn.execute('select value from config where id=0').fetchone()[0])==stamp,'stale parent')
    seen={}
    totals=collections.Counter()
    for rec in parents:
        i=rec['index']
        known=conn.execute('select root,record from cases where id=?',(i,)).fetchone()
        if known:
            check(known[0]==rec['source'],'unexpected source')
            info=json.loads(known[1])
        else:
            tic=cpu()
            src=render(rec['kind'],rec['number'])
            check(sha(src)==rec['source'],'parent signature')
            with tempfile.TemporaryDirectory() as folder:
                d=Path(folder)
                (d/'spec.v').write_bytes(src)
                aig(d,'spec','top')
                info=signatures((d/'spec.aig').read_bytes())
                info.update(rec)
            prior={seen[info[k]] for k in ('structure','samples') if info[k] in seen}
            if prior:info['duplicate_of']=sorted(prior)
            conn.execute('insert into cases values(?,?,?,?)',(i,rec['source'],json.dumps(info),cpu()-tic))
            conn.commit()
        for key in ('structure','samples'):seen.setdefault(info[key],i)
        totals['duplicate' if 'duplicate_of' in info else info['fold']]+=1
        if i<4 or (i+1)%100==0:print(i,info['nodes'],dict(totals),round(cpu()-start,2),flush=True)
    receipt=dict(config=stamp,cases=ordered(conn),counts=dict(totals))
    body=json.dumps(receipt,sort_keys=True,separators=(',',':'))
    conn.close()
    if a.registry.exists():check(body==a.registry.read_text(),'registry changed')
    else:a.registry.write_text(body)
    print('verified',len(parents),dict(totals),digest(a.registry),round(cpu()-start,2),round(time.monotonic()-begin,2))


def ordered(conn):
    return [json.loads(row[0]) for row in conn.execute('select record from cases order by id')]


def read(path,parents):
    rec=json.loads(path.read_bytes())
    check(rec['config']['parents']==digest(parents) and rec['config']['algorithm']==digest(HERE/'registry.py'),
          'preparation mismatch')
    entries=verify(parents)
    seen={}
    for expect,r in zip(entries,rec['cases'],strict=True):
        check(all(r[k]==v for k,v in expect.items()),'parent')
        prior={seen[r[k]] for k in ('structure','samples') if r[k] in seen}
        check(sorted(prior)==r.get('duplicate_of',[]),'deduplication')
        for k in ('structure','samples'):seen.setdefault(r[k],r['index'])
    return rec['cases']


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('parents','output','registry'):p.add_argument(k,type=Path)
    run(p.parse_args())
