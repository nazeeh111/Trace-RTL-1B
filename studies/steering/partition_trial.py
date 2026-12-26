"""Does predicate recovery translate to savings after logic mapping?"""
from partition import (code,Path,torch,np,raw,document,write,check,sha,source,restore,
               emit,verify,DP,trace,CLASSICAL,truth,propose,compile_pair,summary,risk,file_sha)
from analog import restore as fill_policy
from collect_bus import cpu,open_db,cfg,fetch,dump,measured
from collections import Counter
from itertools import islice
import argparse


def experiment(t,methods,fills,cache,measure):
    pool={}
    rows={}
    def add(name,g,note,elapsed):
        h=sha(g.binary())
        pool[h]=g
        rows[name]=dict(graph=h,size=len(g.gates)-g.n-1,estimate=risk(summary(g)),
                        action=note,cpu=cpu()-elapsed)
    start=cpu()
    _,seq=DP(t.data).best
    add('axis',verify(t,emit(t,seq)),dict(plan=seq),start)
    start=cpu()
    _,seq=min(trace(t.data)[0])
    add('recode',verify(t,emit(t,seq)),dict(plan=seq),start)
    for name,(actor,shuffle) in methods.items():
        start=cpu()
        if name=='duplicate':
            _,inv,cnt=np.unique(t.data,axis=0,return_inverse=True,return_counts=True)
            mask=inv.reshape(-1)==cnt.argmax()
            if mask.all():mask[0]=False
        elif name=='halves':mask=np.arange(len(t.data))>=len(t.data)//2
        else:mask=propose(t,actor,shuffle)
        for tag,fill in fills.items():
            g,note=compile_pair(t,mask,fill)
            add(name+'_'+tag,g,note,start)
            start=cpu()
    if not measure:return dict(arms=rows,graphs=len(pool))
    tick=cpu()
    pending=[h for h in pool if h not in cache]
    it=iter(pending)
    while group:=list(islice(it,max(1,min(12,768//t.width)))):
        data=measured([pool[h] for h in group])
        for h,(a,s,key) in zip(group,data,strict=True):
            check(0<a and -100<s<=2 and len(key)==64,'missing result')
            cache[h]=(a,s,key)
    for entry in rows.values():entry['mapped']=cache[entry['graph']]
    return dict(arms=rows,graphs=len(pool),mapped=len(pending),mapping_cpu=cpu()-tick)


def scores(rows):
    results={}
    for row in rows:
        def cost(key):
            r=row['arms'][key]
            if 'mapped' not in r:return r['estimate']
            a,s,k=r['mapped']
            return a if s>=0 else np.inf
        a=cost('axis')
        b=min(a,cost('recode'))
        oracle=min(cost(k) for k in row['arms'] if k.split('_')[0] in CLASSICAL+('duplicate','halves'))
        for key in row['arms']:
            c=results.setdefault(key,Counter())
            v=cost(key)
            c.update(n=1,time=row['arms'][key]['cpu'],late=int(not np.isfinite(v)))
            if not np.isfinite(b) or b<=0:
                c.update(unresolved=1)
                continue
            c.update(win=int(v<b),loss=int(v>b),saving=1-min(v,b)/b,
                     relative=1-v/b if np.isfinite(v) else 0.,unique=int(v<min(b,oracle)))
    return {k:dict(v) for k,v in results.items()}


def run(a):
    torch.set_num_threads(1)
    book=document(a.book)
    agents={k:(k,False) for k in CLASSICAL+('duplicate','halves')}
    weights={}
    for text in a.model:
        name,value=text.split('=')
        check(name.isalpha() and name not in agents,'agent id')
        path=Path(value)
        model,_=restore(path)
        weights[name]=file_sha(path)
        agents[name]=(model,False)
        if name==a.shuffle:agents[name+'shuffle']=(model,True)
    fills={'nearest':'nearest','strong':'strong'}
    if a.repair:
        fills['repair']=fill_policy(a.repair)[0]
        weights['repair']=file_sha(a.repair)
    conf=dict(methods=list(agents),fills=list(fills),weights=weights,
         version=sha(Path(__file__).read_bytes()+code().encode()),suite=cfg(book),measure=a.measure)
    archive={}
    if a.cache:
        for row in document(a.cache)['rows']:
            archive[row['record']['hash']]={v['graph']:v['mapped'] for v in row['impl'].values()}
    db=open_db(a.db,conf)
    rows=[]
    tick=cpu()
    for i,rec in enumerate(book['parts'][a.part][:a.limit]):
        row=fetch(db,rec)
        if not row:
            if i%a.lanes!=a.lane:continue
            t=source(rec)
            row=dict(record=rec,**experiment(t,agents,fills,archive.get(rec['hash'],{}),a.measure))
            with db:db.execute('insert into trials values(?,?,?,?)',(rec['hash'],a.part,i,dump(row)))
        rows.append(row)
        if i<2 or i%8==7:print(i,rec['family'],row['graphs'],row.get('mapped',0),round(cpu()-tick,3),flush=True)
    if len(rows)!=a.limit:
        check(a.lanes>1,'missing cases')
        return
    results=scores(rows)
    for k,v in results.items():
        print(k,v['win'],v['loss'],v['unique'],round(v['saving']*100/v['n'],4),
              round(v['relative']*100/v['n'],4),flush=True)
    if a.export:write(a.export,dict(config=conf,part=a.part,scores=results,rows=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('book','db'):p.add_argument(name,type=Path)
    for name in ('repair','cache','export'):p.add_argument('--'+name,type=Path)
    p.add_argument('--part',choices=('train','selection'),default='selection')
    p.add_argument('--model',nargs='*',default=[])
    p.add_argument('--shuffle',default='full')
    p.add_argument('--measure',action='store_true')
    for k,v in dict(limit=140,lane=0,lanes=1).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
