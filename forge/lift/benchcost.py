"""Check solutions on the original truth spaces, then map isolated lane programs."""
import argparse,time,json,sqlite3
from collections import Counter
from functools import lru_cache
from pathlib import Path
from cells import measure,identity,isolate,LIB_HASH,ROOT,cpu,N
from diagnose import bench,digest,source_hash,verify

def measure_all(path,programs,batch):
    db=sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS info(stamp text);
        CREATE TABLE IF NOT EXISTS prices(id text primary key,area real,slack real,groupid text);
        CREATE TABLE IF NOT EXISTS samples(groupid text primary key,n int,cpu real,wall real);
    """)
    stamp=digest(LIB_HASH.encode()+str(batch).encode()+source_hash().encode()+
                 (ROOT/'pairs/localcost.py').read_bytes()+(ROOT/'lift/cells.py').read_bytes())
    key=db.execute('select stamp from info').fetchone()
    if key and key[0]!=stamp:raise ValueError('incompatible measurement cache')
    if not key:db.execute('insert into info values (?)',(stamp,))
    done={r[0] for r in db.execute('select id from prices')}
    todo=sorted(set(programs)-done)
    for start in range(0,len(todo),batch):
        keys=todo[start:start+batch]
        c=cpu();w=time.monotonic()
        result,group=measure([programs[k] for k in keys],N)
        with db:
            db.executemany('insert into prices values(?,?,?,?)',[(k,a,s,group) for k,(a,s,_) in zip(keys,result)])
            db.execute('insert into samples values(?,?,?,?)',(group,len(keys),cpu()-c,time.monotonic()-w))
        print('verified',start+len(keys),len(todo),'new maps',flush=True)
    prices={k:(a,t) for k,a,t in db.execute('select id,area,slack from prices')}
    metrics=dict(zip(['programs','cpu','wall'],db.execute('select sum(n),sum(cpu),sum(wall) from samples').fetchone()))
    db.close()
    return prices,metrics

def compare(left,right):
    c=Counter()
    for a,b in zip(left,right,strict=True):
        if a['digest']!=b['digest']:raise ValueError('unpaired trials')
        x,y=a.get('area'),b.get('area')
        if x is None or y is None:
            c['neither' if x==y else 'won' if x is None else 'lost']+=1
            continue
        c['smaller' if y<x else 'larger' if y>x else 'equal']+=1
        c['common']+=1
        c['left']+=x
        c['right']+=y
        c['left_delay']+=2-a['slack']
        c['right_delay']+=2-b['slack']
    if c['left']:c['reduction_percent']=100*(1-c['right']/c['left'])
    return {k:round(v,6) for k,v in c.items()}

def report(args):
    programs={};entry={}
    problems=lru_cache(None)(bench)
    for group in args.groups:
        entry[group]={}
        for name,folder,label in args.arm:
            o=json.loads((Path(folder)/f'{group}-{label}.json').read_text())
            ctrl=o['control']
            tasks=problems(group,ctrl['count'],ctrl['start'])
            if ctrl['code']!=source_hash() or ctrl['corpus']!=digest(''.join(k for _,k,_ in tasks).encode()):raise ValueError('task lock')
            metrics=[]
            for (seed,key,t),r in zip(tasks,o['runs'],strict=True):
                if key!=r['digest'] or seed!=r['seed']:raise ValueError('task identity')
                row={k:r[k] for k in ('seed','digest','cpu','wall','first','expanded','cost')}
                if r['plan'] is not None:
                    verify(t,r['plan'])
                    g=isolate(t,r['plan'])
                    k=identity(g)
                    programs[k]=g
                    row['program']=k
                metrics.append(row)
            if name in entry[group]:raise ValueError('repeated label')
            entry[group][name]=dict(control=ctrl,runs=metrics)
    prices,cost=measure_all(args.cache,programs,args.batch)
    summary={}
    for group,arms in entry.items():
        summary[group]={}
        for name,r in arms.items():
            rows=r['runs']
            solved=[a for a in rows if 'program' in a]
            for row in solved:row['area'],row['slack']=prices[row['program']]
        for name,r in arms.items():
            rows=r["runs"]
            solved=[a for a in rows if "program" in a]
            summary[group][name]=dict(solved=len(solved),total=len(rows),late=sum(r['slack']<0 for r in solved),
                search_cpu=round(sum(r['cpu'] for r in rows),4),search_wall=round(sum(r['wall'] for r in rows),4),
                paired={n:compare(arms[n]['runs'],rows) for n in args.reference})
            print(group,name,summary[group][name],flush=True)
    args.out.write_text(json.dumps(dict(library=LIB_HASH,measurement=cost,summary=summary,arms=entry),separators=(',',':'))+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--arm',nargs=3,action='append',required=True,metavar=('NAME','DIR','LABEL'))
    p.add_argument('--reference',nargs='+',default=['analytic'])
    p.add_argument('--groups',nargs='+',default=['small','validate'])
    p.add_argument('--batch',type=int,default=128)
    report(p.parse_args())
