"""Evaluate neural completion as a semantics-preserving construction rule.

The mask can cover an entire word, common data, broadcast or constants.
The learner writes a latent circuit and the compiler realizes every required
exception. Ablations have the same opportunity to hypothesize a new table.
"""
from analog import (np,torch,Path,raw,sha,check,code,document,write,source,hypotheses,probe,
                    splice,infer,rank,summary,risk,restore,file_sha,time,DP,emit,verify)
from oracle import trace
from collect_bus import cpu,open_db,cfg,fetch,dump,measured
from itertools import islice
from collections import Counter
import argparse


METHODS='column distance translation cube strong plurality first'.split()


def version():return sha(Path(__file__).read_bytes()+code().encode())


def offer(t,net,shuffle=False,take=1,*,allow_base=True,force=False):
    """A fixed quota of masks per problem and one complete proposal per mask."""
    opts={}
    def add(g,plan):
        h=sha(g.binary())
        if h in opts:return
        profile=summary(g)
        opts[h]=(g,dict(graph=h,plan=plan,profile=profile,cost=risk(profile)))
    simple=isinstance(net,str) and net in ('recode','axis')
    if simple or allow_base:
        if simple and net=='recode':opts0=sorted(trace(t.data)[0])[:take]
        else:opts0=[DP(t.data).best]
        for val,steps in opts0:
            add(verify(t,emit(t,steps)),dict(mode='base',steps=steps))
        if simple:return list(opts.values()),len(opts)
    basekey=next(iter(opts),None)
    for mode,mask in hypotheses(t):
        values=infer(t,mask,net,shuffle)
        graph,details=splice(t,mask,values)
        add(graph,dict(mode=mode,**details))
    if force and len(opts)>1:opts.pop(basekey,None)
    return sorted(opts.values(),key=lambda x:x[1]['cost'])[:take],len(opts)


def replay(t,item):
    plan=item['plan']
    if plan['mode']=='base':g=verify(t,emit(t,plan['steps']))
    else:
        mask=dict(hypotheses(t))[plan['mode']]
        g,r=splice(t,mask,plan['prediction'],plan['steps'])
        check(raw(plan)==raw(dict(mode=plan['mode'],**r)),'latent replay')
    check(sha(g.binary())==item['graph'] and summary(g)==item['profile']
          and risk(item['profile'])==item['cost'],'changed construction')
    return g


def intervene(t,arms,take,archive,force,measure):
    clocks={}
    graphs={}
    options={}
    for label,(net,mix) in arms.items():
        tick=cpu()
        candidates,tried=offer(t,net,mix,take,force=force)
        clocks[label]=dict(seconds=cpu()-tick,tried=tried)
        check(candidates,'empty option set')
        for graph,d in candidates:
            graphs[d['graph']]=graph
            options.setdefault(label,[]).append(d)
    done=cpu()
    stats={}
    if measure:
        cache={q['graph']:q['mapped'] for q in archive}
        pending=[h for h in graphs if h not in cache]
        items=iter(pending)
        while group:=list(islice(items,max(1,min(12,768//t.width)))):
            rows=measured([graphs[h] for h in group])
            for h,triple in zip(group,rows,strict=True):
                a,s,m=triple
                check(a>0 and -100<s<=2 and len(m)==64,'mapping')
                cache[h]=triple
        for label,series in options.items():
            for x in series:x['mapped']=cache[x['graph']]
        stats.update(cpu=cpu()-done,maps=len(pending))
    return dict(arms=options,costs=clocks,unique=len(graphs),**stats)


def totals(rows,slot,metric):
    accum={}
    for row in rows:
        def cost(key):
            if metric=='estimate':return min(q['cost'] for q in row['arms'][key][:slot])
            return min((q['mapped'][0] for q in row['arms'][key][:slot] if q['mapped'][1]>=0),
                       default=float('inf'))
        base=cost('axis')
        recode=min(cost('recode'),base)
        strong=min(cost('strong'),base)
        optimistic=min(cost(k) for k in ('axis','recode',*METHODS))
        for name,arms in row['arms'].items():
            x=cost(name)
            s=accum.setdefault(name,Counter())
            s.update(n=1,cpu=row['costs'][name]['seconds'],late=int(not np.isfinite(x)),
                     latent=int(arms[0]['plan']['mode']!='base'))
            if not np.isfinite(base) or base<=0:
                s.update(unresolved=1)
                continue
            z=min(x,base)
            s.update(win=int(z<recode),loss=int(z>recode),oracle=int(z<optimistic),
                     saving=1.-z/base,relative=1.-z/recode,analytic=1.-z/strong,
                     signed=1.-x/base if np.isfinite(x) else 0.)
    return {k:dict(v) for k,v in accum.items()}


def run(a):
    torch.set_num_threads(1)
    book=document(a.book)
    arms={k:(k,False) for k in ['axis','recode',*METHODS]}
    info={}
    for spec in a.model:
        tag,filename=spec.split('=')
        path=Path(filename)
        check(tag.isidentifier() and tag not in arms,'alias')
        net,_=restore(path)
        arms[tag]=(net,False)
        info[tag]=file_sha(path)
        if tag==a.shuffle:arms[tag+'_shuffle']=(net,True)
    config=dict(code=version(),panel=cfg(book),slot=a.slot,weights=info,methods=list(arms),
                measured=a.measure,force=a.force)
    previous={}
    if a.cache:
        for row in document(a.cache)['rows']:previous[row['record']['hash']]=list(row['impl'].values())
    db=open_db(a.db,config)
    tick=cpu()
    rows=[]
    records=book['parts'][a.part][:a.limit]
    for i,rec in enumerate(records):
        row=fetch(db,rec)
        if not row:
            if i%a.lanes!=a.lane:continue
            bank=previous.get(rec['hash'],[])
            result=intervene(source(rec),arms,a.slot,bank,a.force,a.measure)
            row=dict(record=rec,**result)
            with db:db.execute('insert into trials values(?,?,?,?)',(rec['hash'],a.part,i,dump(row)))
        check(row['record']==rec and set(row['arms'])==set(arms),'population')
        if a.verify:
            t=source(rec)
            for opts in row['arms'].values():
                for x in opts:replay(t,x)
        rows.append(row)
        if len(rows)<=2 or len(rows)%10==0:
            print(i,rec['family'],row['unique'],row.get('maps'),round(cpu()-tick,2),
                  [q[0]['cost'] for q in row['arms'].values()],flush=True)
    results={}
    for metric in ['estimate']+(['area'] if a.measure else []):
        for n in sorted({1,a.slot}):
            tab=totals(rows,n,metric)
            results[metric+str(n)]=tab
            for k,z in tab.items():
                print(metric,n,k,z['n'],z['latent'],z['win'],z['loss'],z['oracle'],
                      *(round(z[m]/z['n'],5) for m in ('saving','relative','analytic','signed')),
                      round(z['cpu'],2),flush=True)
    if a.out:
        check(len(rows)==len(records),'incomplete experiment')
        write(a.out,dict(settings=config,rows=rows,results=results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('db',type=Path)
    p.add_argument('--part',choices=('selection','train'),default='selection')
    p.add_argument('--model',nargs='*',default=[])
    p.add_argument('--shuffle',default='full')
    for k in ('cache','out'):p.add_argument('--'+k,type=Path)
    for k in ('force','verify','measure'):p.add_argument('--'+k,action='store_true')
    for k,d in dict(slot=1,lanes=1,lane=0,limit=140).items():p.add_argument('--'+k,type=int,default=d)
    run(p.parse_args())
