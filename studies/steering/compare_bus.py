"""Execute isolated steering schedules under equal remapping slot ceilings.

Use unquantized or native INT8 weights. The transfer split requires an
explicit method commitment. A comparison is an isolated remapping study,
never authorization to replace RTL. All transfer parents stay in the sum.
"""
from pathlib import Path
from collections import Counter
import re
import argparse
import time
from routing import uniform,sha,raw,check
from tablegen import read,write,restore as rebuild
from oracle import DP,greedy,trace,revision
from feedback import database
from chooser import torch,fingerprint,restore,decode,file_sha
from collect_bus import (open_db,execute,cpu,dump,fetch,cfg,seeds)


def strategies(a):
    methods={}
    describe={}
    for item in a.models:
        label,which,path=item.split('=',2)
        check(re.fullmatch('[a-zA-Z][a-zA-Z0-9_]*',label) and label not in methods and
              label not in ('fixed','axis','lift','greedy','sample'),'duplicate or invalid policy')
        check(which in ('choice','plain'),'policy type')
        f=Path(path)
        net,header=restore(f)
        methods[label]=(which,net)
        describe[label]=dict(weights=file_sha(f),type=which,precision=header['precision'])
    return methods,describe


def generate(t,models,slots):
    plans={}
    cost={}
    bases=seeds(t)
    n=t.selectors
    def store(key,t0,calls,candidates):
        check(len(candidates)>=slots,'not enough proposals')
        cost[key]=dict(seconds=time.process_time()-t0,expanded=calls)
        for i,p in enumerate(candidates[:slots]):
            label=key+'-'+str(i)
            check(label not in plans,'name')
            plans[label]=p
    # Strong fixed schedule combines binary and four-way programs.
    start=time.process_time()
    store('fixed',start,0,[uniform(n,1),uniform(n,1,True),uniform(n,2)])
    start=time.process_time()
    store('sample',start,0,[bases['sample-'+str(j)+'-0'] for j in range(slots)])
    start=time.process_time()
    axis=DP(t.data)
    store('axis',start,axis.work,[p for v,p in sorted(axis.options)])
    start=time.process_time()
    ranked,_,work=trace(t.data)
    store('lift',start,work,[p for v,p in sorted(ranked)])
    start=time.process_time()
    store('greedy',start,None,[greedy(t.data)[1],greedy(t.data,False)[1],uniform(n,2,True)])
    for label,(mode,net) in models.items():
        start=time.process_time()
        opts=[decode(net,t,mode=='choice',j) for j in range(slots)]
        store(label,start,sum(z for _,_,z in opts),[p for v,p,z in opts])
    return plans,cost


def protocol(a,book,methods):
    check(1<=a.slots<=3 and a.part in ('selection','transfer'),'schedule')
    return dict(version=sha(Path(__file__).read_bytes()),search=revision(),models=methods,network=fingerprint(),
                settings=cfg(book),slots=a.slots,part=a.part,parents=len(book['parts'][a.part]))


def valid(r):
    a,s,h=r['mapped']
    return s>=0 and a>0 and len(h)==64


def calculate(rows,slots):
    check(rows,'empty')
    terms={}
    for record in rows:
        r=record['impl']
        base=r['fixed-0']
        for k in record['cost']:
            stats=terms.setdefault(k,Counter())
            stats.update(count=1,cpu=record['cost'][k]['seconds'])
            opts=[r[k+'-'+str(i)] for i in range(slots)]
            stats.update(late=sum(not valid(t) for t in opts))
            if not valid(base):
                stats.update(unresolved=1)
                continue
            reference=base['mapped'][0]
            values=[t['mapped'][0] for t in opts if valid(t)]
            if not values:
                stats.update(no_valid=1)
                after=reference
            else:after=min(values)
            diff=1-after/reference
            stats.update(valid=int(bool(values)),improved=int(diff>0),worse=int(diff<0),gain=max(0.,diff),signed=diff,
                         ties=int(bool(values) and diff==0))
            strongest=min(t['mapped'][0] for t in [base,*[r['axis-'+str(i)] for i in range(slots)]] if valid(t))
            stats.update(over_axis=1-min(after,reference)/strongest,
                         axis_wins=int(after<strongest),axis_losses=int(min(after,reference)>strongest))
    return {k:dict(v) for k,v in terms.items()}


def run(a):
    torch.set_num_threads(1)
    book=read(a.book)
    models,description=strategies(a)
    plan=protocol(a,book,description)
    if a.register:
        check(a.plan and not a.plan.exists(),'commitment already exists')
        write(a.plan,plan)
        print(sha(raw(plan)))
        return
    if a.part=='transfer' or a.plan:
        check(a.plan and read(a.plan)==plan,'policy or budget changed')
    check(a.part!='transfer' or not a.cache,'transfer cache forbidden')
    db=open_db(a.db,plan)
    original=database(a.cache,cfg(book)) if a.cache else None
    records=book['parts'][a.part][:a.limit]
    check(0<=a.lane<a.lanes and a.limit>0,'range')
    tick=cpu()
    start=time.monotonic()
    done=0
    if not a.report:
        for j,rec in enumerate(records):
            if j%a.lanes!=a.lane or fetch(db,rec):continue
            t=rebuild(rec)
            old=fetch(original,rec) if original else None
            programs,cost=generate(t,models,a.slots)
            record=execute(t,programs,old['impl'].values() if old else [])
            record.update(cost=cost,record=rec)
            with db:db.execute('insert into trials values(?,?,?,?)',(rec['hash'],a.part,j,dump(record)))
            done+=1
            print(a.part,j,rec['family'],done,record['mapped'],round(cpu()-tick,2),round(time.monotonic()-start,2),flush=True)
        if a.lanes>1:return
    check(a.part!='transfer' or len(records)==plan['parents'],'transfer coverage')
    items=[fetch(db,r) for r in records]
    check(all(items),'incomplete ledger')
    result=dict(settings=plan,first=calculate(items,1),search=calculate(items,a.slots))
    if a.report:write(a.report,dict(summary=result,rows=items))
    for k,v in result['search'].items():
        print(k,v['count'],v.get('improved',0),v.get('worse',0),round(v['gain']/v['count'],6),
              round(v['signed']/v['count'],6),round(v['cpu'],4))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('db',type=Path)
    p.add_argument('models',nargs='+')
    p.add_argument('--cache',type=Path)
    p.add_argument('--plan',type=Path)
    p.add_argument('--register',action='store_true')
    p.add_argument('--report',type=Path)
    p.add_argument('--part',choices=['selection','transfer'],default='selection')
    for key,value in dict(slots=1,limit=1<<20,lanes=1,lane=0).items():
        p.add_argument('--'+key,type=int,default=value)
    run(p.parse_args())
