"""Transplant exact continuations from training trajectories into new paths.

The only shared keys are the full transformed relations. Use the same
fixed menus with and without the suffix bank, charging phase and all
introduced gates after rechecking on the original rows.
"""
from residual import (HERE,Path,check,code as logic,sha,map_all,Problem,Solution,replay,
    restore,trace,export,compose,hashlib)
from collections import Counter,defaultdict
import argparse
import gzip
import json
import os
import resource
import sqlite3
import time
import zlib

LIMIT=10
TRUE='ea0ddba382676e7e2cd039dc2a5fc7922b385df164829d64cceb39bffb3ee83d'


def code():return sha(Path(__file__).read_bytes()+logic().encode())
def raw(o):return json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def dump(o):return zlib.compress(raw(o),3)
def read(b):return json.loads(zlib.decompress(b))
def checksum(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def program(a):
    return bytes((a.roots[0]+2,a.roots[1]+2,*[x for gate in a.gates for x in gate]))


def decode(data):
    check(len(data)%3==2 and 2<=len(data)<=32,'program length')
    return Solution(tuple(zip(data[2::3],data[3::3],data[4::3],strict=True)),(data[0]-2,data[1]-2))


def stream(a):
    with gzip.open(a.ledger,'rb') as f:
        head=json.loads(next(f))
        check(head['prefix']==0,'not the complete training population')
        for j,b in enumerate(f):
            n,pos,stamp,u,v,entries=json.loads(b)
            if a.blocks and j>=a.blocks:return
            yield j,sha(b),entries


def original(e):
    p=Problem(tuple(e[7]),tuple(e[8]),e[9])
    n=len(p.inputs)
    seen={}
    for _,item,price in e[10]:
        if item is None:continue
        a=Solution(tuple(tuple(gate) for gate in item[0]),tuple(item[1])).prune(n)
        if a in seen:
            check(seen[a]==price,'duplicate price')
            continue
        seen[a.verify(p)]=price
    return p,seen


def harvest(entries):
    jobs={}
    counts=Counter()
    for rec in entries:
        if rec[4]:continue
        p,programs=original(rec)
        n=len(p.inputs)
        counts.update(states=1,programs=len(programs))
        for a in programs:
            for m,table,lits,t in trace(p,a):
                suffix=export(a,n,m,lits,t)
                check(compose(a.gates[:m],n,lits,t,suffix)==a,'wire relocation')
                key=(table,program(suffix))
                counts.update(segments=1)
                if key in jobs:continue
                suffix.verify(restore(table))
                jobs[key]=rec[2],len(lits),suffix,rec[0]
    rows=list(jobs.items())
    if not rows:return [],counts
    charges=map_all([(n,q) for _,(_,n,q,_) in rows])
    proposals=[]
    for ((tab,shape),(parent,n,q,example)),cost in zip(rows,charges,strict=True):
        check(program(decode(shape))==shape,'encoding')
        price=replay(restore(tab),q,cost)
        proposals.append([tab.hex(),shape.hex(),price,parent,example])
    counts['stored']=len(proposals)
    return proposals,counts


def add(bank,rows,cap):
    for key,shape,price,parent,source in rows:
        k=bytes.fromhex(key)
        z=bytes.fromhex(shape)
        group=bank.setdefault(k,{})
        if z in group:
            check(group[z][0]==price,'canonical price')
            continue
        group[z]=(price,parent,source)
        if len(group)>cap:
            loser=max(group,key=lambda w:(group[w][0],len(w),w))
            del group[loser]


def merge(p,programs,parent,bank,depth):
    n=len(p.inputs)
    base=min(programs.values(),default=255)
    stats=Counter(states=1,solved=int(base<255),base=min(base,254) if base!=255 else 0)
    if not programs:return {},stats
    offers={}
    visited=set(programs)
    wave=list(programs)
    for step in range(depth):
        offers_now={}
        for a in wave:
            for m,table,lits,t in trace(p,a):
                group=bank.get(table)
                stats['visits']+=1
                if not group:continue
                stats['hits']+=1
                for key,(price,donor,source) in group.items():
                    if donor==parent:continue
                    size=m+(len(key)-2)//3
                    if size>LIMIT:continue
                    stats['attempts']+=1
                    other=decode(key)
                    form=compose(a.gates[:m],n,lits,t,other)
                    if form in visited:continue
                    form.verify(p)
                    visited.add(form)
                    offers_now[form]=[step,source,donor,program(a).hex(),m,key.hex(),table.hex(),list(lits),t]
        if not offers_now:break
        group=list(offers_now)
        prices=map_all([(n,a) for a in group])
        wave=[]
        for a,price in zip(group,prices,strict=True):
            q=replay(p,a,price)
            offers[a]=(q,offers_now[a])
        # For repeated transplantation retain two parents. The first is
        # the best observed price and the second can cross an uphill step.
        wave=sorted(group,key=lambda a:(offers[a][0],len(a.gates),program(a)))[:2]
    stats.update(offered=len(offers),novel=int(bool(offers)))
    if not offers:
        stats['best']=base
        return {},stats
    winner=min(offers,key=lambda a:(offers[a][0],len(a.gates),program(a)))
    val,how=offers[winner]
    stats.update(best=min(base,val),cheaper=int(val<base),tied=int(val==base),gap=max(0,base-val),
                 regressed=int(val>base),new_prefix_win=int(how[4]>0 and val<base),
                 multi_win=int(how[0]>0 and val<base))
    if val>=base:return {},stats
    seq=[]
    while winner in offers:
        amount,journal=offers[winner]
        seq.append([program(winner).hex(),amount,*journal])
        winner=decode(bytes.fromhex(journal[3]))
    check(winner in programs,'missing predecessor')
    stats.update(start_worse=int(programs[winner]>base),
                 uphill=int(any(r[1]>base for r in seq[1:])))
    return dict(charge=base,donor_chain=seq[::-1]),stats


def checkpoint(db,kind,idx,tag,fn):
    row=db.execute('select payload,hash,query,seconds,wall from records where kind=? and id=?',(kind,idx)).fetchone()
    if not row:
        tic=time.process_time()
        wall=time.monotonic()
        payload=dump(fn())
        row=payload,sha(payload),tag,time.process_time()-tic,time.monotonic()-wall
        with db:db.execute('insert into records values(?,?,?,?,?,?,?)',(kind,idx,*row))
    payload,key,value,t,u=row
    check(value==tag and sha(payload)==key,'different intervention')
    return read(payload),t,u,key


def main(a):
    check(checksum(a.ledger)==TRUE and a.blocks>=0 and 1<=a.cap<=20 and 1<=a.rounds<=4,'input')
    db=sqlite3.connect(a.db)
    db.executescript('''
    pragma journal_mode=WAL;
    create table if not exists records(kind text,id integer,payload blob,hash text,query text,
      seconds real,wall real,primary key(kind,id));
    ''')
    bank={}
    counts=Counter()
    work=time.process_time()
    wall=time.monotonic()
    h=hashlib.sha256()
    version=code()
    for j,tag,entries in stream(a):
        (data,stats),t,u,key=checkpoint(db,'harvest',j,sha(raw([tag,version])),lambda:harvest(entries))
        h.update(key.encode())
        add(bank,data,a.cap)
        counts.update(stats)
        counts.update(cpu=t,seconds=u)
        if j%5==0:print('bank',j,len(bank),counts['stored'],counts['segments'],round(counts['cpu'],2),
                         resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    h.update(raw([version,a.blocks,a.cap,a.rounds]))
    token=h.hexdigest()
    print('snapshot',token,'keys',len(bank),'forms',sum(map(len,bank.values())),dict(counts),flush=True)
    summary=[Counter(),Counter()]
    for j,key,rows in stream(a):
        def apply():
            result=[]
            for row in rows:
                p,forms=original(row)
                joined,stats=merge(p,forms,row[2],bank,a.rounds)
                result.append([row[0],row[4],joined,stats])
            return result
        data,t,u,dg=checkpoint(db,'transfer-'+token,j,key,apply)
        h.update(dg.encode())
        counts.update(application=t,application_seconds=u)
        for record,(item,split,outcome,stats) in zip(rows,data,strict=True):
            check(record[0]==item and record[4]==split,'misaligned')
            summary[split].update(stats)
        if j%5==0:print('joins',j,round(counts['application'],2),[(r['states'],r['offered'],r['cheaper'],r['gap']) for r in summary],flush=True)
    for i,answer in enumerate(summary):
        check(answer['base']==answer['gap']+answer['best'],'cost')
        print('evaluation',i,dict(answer),flush=True)
    print('end',token,h.hexdigest(),dict(counts),time.process_time()-work,time.monotonic()-wall,
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ledger',type=Path)
    parser.add_argument('db',type=Path)
    parser.add_argument('--blocks',type=int,default=0)
    parser.add_argument('--cap',type=int,default=4)
    parser.add_argument('--rounds',type=int,default=2)
    main(parser.parse_args())
