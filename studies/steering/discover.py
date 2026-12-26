"""Does the learned trajectory model create better programs at a fixed budget?

All policies have the same beam width, completion count and external
mapping slots. Record actual CPU expenses and expanded nodes as well.
Same-design cached measurements are only used for development, and only
after a full construction has been chosen, checked and hashed.
"""
from compare_bus import (generate,calculate,check,raw,torch,sha,read,rebuild,write,open_db,
                         cpu,fetch,dump,execute,cfg,revision,file_sha,Path,time,argparse,database)
from planning import search,version,restore
from rival import settings
from tablegen import restore as table
from routing import emit,verify
from collections import Counter


def options(t,nets,budget):
    k=budget['take']
    programs,cost=generate(t,{},k)
    paths={}
    for tag,net in [('analytic',None),*nets.items()]:
        for mode in (['free','monotone']+(['shuffle'] if net is not None else [])):
            label=tag+'_'+mode
            start=time.process_time()
            result,counters=search(t,net,monotone=mode=='monotone',shuffled=mode=='shuffle',**budget)
            elapsed=time.process_time()-start
            check(0<len(result)<=k,'no incumbent')
            paths[label]=result
            cost[label]=dict(seconds=elapsed,distinct=len(result),**counters)
            # Charge an unused slot for each missing distinct proposal.
            for j in range(k):
                programs[label+'-'+str(j)]=result[min(j,len(result)-1)]['plan']
    return programs,cost,paths


def scores(items,k):
    stats=calculate(items,k)
    for label,totals in stats.items():
        if label not in items[0]['paths']:continue
        aux=Counter()
        for item in items:
            pool=item['paths'][label][:k]
            base=item['impl']['fixed-0']['mapped']
            aux.update(more=int(bool(pool[0]['increases'])),tried=item['cost'][label]['programs'])
            for j,option in enumerate(pool):
                actual=item['impl'][label+'-'+str(j)]
                check(actual['graph']==option['graph'],'changed graph')
                if label.endswith('_monotone'):check(not option['increases'],'monotone violation')
            if not label.endswith('_free') or base[1]<0:continue
            limited=label[:-5]+'_monotone'
            def best(name):
                entries=[(base[0],False)]
                for j,row in enumerate(item['paths'][name][:k]):
                    a,s,_=item['impl'][name+'-'+str(j)]['mapped']
                    if s>=0:entries.append((a,bool(row['increases'])))
                return min(entries)
            first,inc=best(label)
            second,_=best(limited)
            aux.update(net_vs_restricted=1-first/second,beats=int(first<second),losses=int(first>second),
                       via_increase=int(first<second and inc))
        totals.update(aux)
    return stats


def main(a):
    torch.set_num_threads(1)
    book=read(a.book)
    nets={}
    keys={}
    for opt in a.model:
        tag,path=opt.split('=',1)
        check(tag.isalpha() and tag!='analytic' and tag not in nets,'tag')
        nets[tag],_=restore(Path(path))
        keys[tag]=file_sha(Path(path))
    budget=dict(take=a.slots,beam=a.beam,probes=a.probes)
    run=dict(planner=version(),protocol=sha(Path(__file__).read_bytes()),comparison=revision(),
             driver=sha(Path(__file__).with_name('compare_bus.py').read_bytes()),
             technology=cfg(book),split=a.part,models=keys,budget=budget)
    if a.register:
        check(a.plan and not a.plan.exists(),'new commitment required')
        write(a.plan,run)
        print(sha(raw(run)))
        return
    if a.part=='transfer' or a.plan:
        check(a.plan and read(a.plan)==run,'missing or changed commitment')
    check(a.part!='transfer' or (not a.cache and not a.rival),'no memoization on test')
    db=open_db(a.db,run)
    memo=[database(path,config) for path,config in [(a.cache,cfg(book)),(a.rival,settings(book))] if path]
    records=book['parts'][a.part][:a.limit]
    check(0<=a.lane<a.lanes and a.limit>0,'range')
    tick=cpu()
    began=time.monotonic()
    if not a.report:
        for j,r in enumerate(records):
            if j%a.lanes!=a.lane or fetch(db,r):continue
            t=table(r)
            programs,cost,paths=options(t,nets,budget)
            previous=[]
            for old in memo:
                item=fetch(old,r)
                if item:previous.extend(item['impl'].values())
            result=execute(t,programs,previous)
            result.update(record=r,cost=cost,paths=paths)
            with db:db.execute('insert into trials values(?,?,?,?)',(r['hash'],a.part,j,dump(result)))
            print(a.part,j,r['family'],result['mapped'],round(cpu()-tick,3),round(time.monotonic()-began,3),flush=True)
        if a.lanes>1:return
    check(a.part!='transfer' or len(records)==len(book['parts'][a.part]),'incomplete holdout')
    items=[fetch(db,r) for r in records]
    check(all(items),'missing record')
    result=dict(spec=run,first=scores(items,1),search=scores(items,a.slots))
    if a.report:write(a.report,dict(summary=result,rows=items))
    for tag,totals in result['search'].items():
        print(tag,totals['count'],round(totals['gain']/totals['count'],6),
              totals['axis_wins'],totals['axis_losses'],totals.get('more',0),
              totals.get('via_increase',0),round(totals['cpu'],4))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('db',type=Path)
    p.add_argument('--model',nargs='*',default=[])
    for key in ('cache','rival','report','plan'):p.add_argument('--'+key,type=Path)
    p.add_argument('--register',action='store_true')
    p.add_argument('--part',choices=['selection','transfer'],default='selection')
    for k,d in dict(slots=1,beam=2,probes=3,limit=1<<20,lane=0,lanes=1).items():
        p.add_argument('--'+k,type=int,default=d)
    main(p.parse_args())
