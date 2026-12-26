"""Paired comparison of reversible search under matched unique trial budgets."""
from swap_search import (version,sample,settings,read,restore,Path,sha,check,raw,Counter,cpu,
                         compare,argparse,time)
from tablegen import write
from collect_bus import open_db,dump,fetch
from feedback import database
import numpy as np


def audit(t,pivot,result,allow):
    rows=result['records']
    r=result['index']
    check(len({tuple(v['perm']) for v in rows})==len(rows),'duplicate assignment')
    check(0<=r<len(rows) and rows[r]['costs'][4]==min(v['costs'][4] for v in rows),'ranking')
    path=[]
    while r>=0:
        item=rows[r]
        path.append([r,item['costs'][4],item['perm']])
        check(-1<=item['parent']<r,'cycle')
        r=item['parent']
    path.reverse()
    rises=sum(a[1]<b[1] for a,b in zip(path,path[1:]))
    check((allow or rises==0) and bool(rises)==rows[result['index']]['barrier'],'invalid path')
    entry=rows[result['index']]
    h=compare(t,pivot,entry['perm'],False,entry['costs'])
    return dict(path=path,rises=rises,trials=len(rows),graph=h,score=entry['costs'][4],
                initial=rows[0]['costs'][4],fixed=min(v['costs'][4] for v in rows[:result['fixed']]),
                digest=sha(raw(rows)))


def experiment(t,seeds,budget):
    data=[]
    for j in range(t.selectors):
        runs={}
        for seed in seeds:
            both=[audit(t,j,sample(t,j,seed,budget,ok),ok) for ok in (True,False)]
            a,b=both
            check((a['trials'],a['initial'],a['fixed'])==(b['trials'],b['initial'],b['fixed']),'budget')
            runs[str(seed)]=both
        data.append(runs)
    return data


def score(rows,seeds):
    result={}
    for seed in seeds:
        stat=Counter()
        for r in rows:
            outcomes=[d[str(seed)] for d in r['tests']]
            for a,b in outcomes:
                q=a['score']
                y=b['score']
                stat.update(trials=a['trials'],wins=int(q<y),losses=int(q>y),cross=int(a['rises']>0),
                            improvement=a['fixed']-q,restricted=b['fixed']-y,cost=a['fixed'],pairs=1,
                            crossed_win=int(q<y and a['rises']>0))
            A=min(a['score'] for a,b in outcomes)
            B=min(b['score'] for a,b in outcomes)
            stat.update(first_parent=int(A<B),second_parent=int(A>B),parents=1,relative=1-A/max(1,B))
        result[str(seed)]=dict(stat)
    return result


def run(a):
    book=read(a.book)
    config=dict(seeds=a.seed,count=a.count,version=version(),book=sha(raw(book)),
                trial=sha(Path(__file__).read_bytes()))
    db=open_db(a.db,config)
    start=cpu()
    begin=time.monotonic()
    records=book['parts']['selection'][:a.limit]
    for idx,r in enumerate(records):
        if fetch(db,r):continue
        t=restore(r)
        tick=cpu()
        data=experiment(t,a.seed,a.count)
        entry=dict(record=r,tests=data,cpu=cpu()-tick)
        with db:db.execute('insert into trials values(?,?,?,?)',(r['hash'],'selection',idx,dump(entry)))
        if idx%10==0:print('parents',idx+1,round(cpu()-start,3),flush=True)
    rows=[fetch(db,r) for r in records]
    data=score(rows,a.seed)
    write(a.report,dict(config=config,summary=data,records=rows))
    print(data,cpu()-start,time.monotonic()-begin)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','db','report'):p.add_argument(k,type=Path)
    p.add_argument('--seed',type=int,nargs='+',default=[725,1987,6131])
    p.add_argument('--limit',type=int,default=140)
    p.add_argument('--count',type=int,default=96)
    run(p.parse_args())
