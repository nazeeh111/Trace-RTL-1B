"""Compare learned and classical paths through the same switch language.

Substitute a complete low-radix network after each proposed partial
matching, including the empty prefix. The search may pass through a
costlier partial circuit. Every completed network is verified from all
original control values. Only the returned proposals consume mapping slots.
"""
from link_policy import (Path,decoder,initial,advance,Graph,np,check,code as model,
                         file_sha,torch,restore,build,sha)
from weave import truth,controls,identity
from routing import selector,uniform,verify,render,emit,raw
from oracle import DP,revision
from alternatives import risk,summary,version as prices
from tablegen import read,write,restore as source
from collections import Counter
import time
import argparse


def code():return sha(Path(__file__).read_bytes()+(model()+revision()+prices()).encode())


def dense(s):
    n=s.n
    width=(n-1).bit_length()
    # Reindex by first observed external code. Pick a value for internal
    # unused codes only, preserving every original control assignment.
    values=np.arange(1<<width,dtype=np.int32)
    if width:values[n:]-=1<<(width-1)
    order=np.full(n,len(s.fibers),np.int32)
    np.minimum.at(order,s.fibers,np.arange(len(s.fibers)))
    fwd=order.argsort()
    inv=fwd.argsort()
    dec=inv[s.fibers]
    data=s.data[fwd[values]]
    check(np.array_equal(data[dec],s.data[s.fibers]),'unused codes')
    return tuple(truth((dec>>j)&1) for j in range(width)),data


def realize(t,prefix,ending):
    g=Graph(t.inputs+t.selectors)
    keys=tuple(2*(i+t.inputs+1) for i in range(t.selectors))
    s=initial(t)
    cache={}
    for step in prefix:
        s,observed=advance(g,keys,s,step['pairs'],cache)
        check(raw(observed)==raw(step),'prefix replay')
    terms,data=dense(s)
    signals=tuple(selector(g,keys,x,cache) for x in terms)
    if terms:g.out=render(g,signals,data,ending)
    else:
        check(not ending,'unneeded suffix')
        g.out=data[0].tolist()
    return verify(t,g.prune())


def search(t,policy,*,partials=True,shortcut=False,monotone=False,shuffle=False,
           endings='binary',take=1,alternate=0,limit=12):
    check(1<=take<=4 and 1<=limit<=16 and endings in ('binary','axis','uniform'),'budget')
    step=decoder(policy,cap=partials,alternate=alternate,shuffle=shuffle)
    g=Graph(t.inputs+t.selectors)
    keys=tuple(2*(i+t.inputs+1) for i in range(t.selectors))
    s=initial(t)
    cache={}
    history=[]
    choices={}
    sequence=[]
    count=Counter()
    start=time.process_time()
    allowed=True
    while True:
        if not shortcut or s.n==1:
            terms,data=dense(s)
            if len(terms)<=1:plans=[uniform(len(terms))]
            elif endings=='axis':
                dp=DP(data)
                plans=[p for cost,p in sorted(dp.options)[:1]]
                count['dynamic']+=dp.work
            elif endings=='uniform':
                plans=[uniform(len(terms),r,v) for r,v in [(1,False),(2,True),(2,False)]]
            else:plans=[uniform(len(terms))]
            options=[]
            for plan in plans:
                dst=realize(t,history,plan)
                desc=summary(dst)
                h=sha(dst.binary())
                options.append((risk(desc),h,desc,plan,dst))
                count['examined']+=1
            score=min(x[0] for x in options)
            if sequence and score>sequence[-1]:
                count['uphill']+=1
                if monotone:allowed=False
            sequence.append(score)
            if allowed:
                for v,h,desc,plan,dst in options:
                    if h not in choices:
                        choices[h]=(v,len(history),h,dict(steps=list(history),ending=plan,path=sequence.copy(),
                            graph=h,score=v,profile=desc),dst)
        if s.n==1:break
        pairs=step(s,len(history)) if len(history)<limit else identity(s)
        s,item=advance(g,keys,s,pairs,cache)
        history.append(item)
        count.update(paired=len(pairs),layers=1,bypass=item['rows']-len(pairs)*2)
    best=sorted(choices.values(),key=lambda x:x[:3])[:take]
    count.update(unique=len(choices),duration=time.process_time()-start,selected=len(best),
                 depth=best[0][1],pass_increase=int(any(y>x for x,y in zip(best[0][3]['path'],best[0][3]['path'][1:]))))
    return [(r,dst) for _,_,_,r,dst in best],dict(count)


def policies(models):
    nets={'reuse':'reuse','size':'size','distance':'distance'}
    signatures={}
    for spec in models:
        name,path=spec.split('=',1)
        check(name.isalpha() and name not in nets,'bad name')
        nets[name],info=restore(Path(path))
        signatures[name]=dict(sha=file_sha(Path(path)),precision=info['precision'])
    return nets,signatures


def trial(t,nets,endings):
    graphs={}
    def note(label,g,price,cost):
        graphs[label]=dict(profile=summary(g),graph=sha(g.binary()),score=price,**cost)
    start=time.process_time()
    dp=DP(t.data)
    axis=emit(t,min(dp.options)[1])
    verify(t,axis)
    note('axis',axis,risk(summary(axis)),dict(duration=time.process_time()-start))
    for key,net in nets.items():
        for mode,kwargs in [('direct',dict(shortcut=True)),('full',{}),('balanced',dict(partials=False))]:
            replies,stats=search(t,net,endings=endings,**kwargs)
            item,g=replies[0]
            note(key+'_'+mode,g,item['score'],stats)
    return graphs


def inspect(a):
    torch.set_num_threads(1)
    book=read(a.book)
    nets,models=policies(a.models)
    rows=[]
    tick=time.process_time()
    for r in book['parts']['selection'][:a.limit]:
        t=source(r)
        outcomes=trial(t,nets,a.endings)
        rows.append(dict(record=r,methods=outcomes))
        if len(rows)%10==0:print('circuits',len(rows),round(time.process_time()-tick,3),flush=True)
    write(a.report,dict(code=code(),models=models,endings=a.endings,rows=rows))
    for key in rows[0]['methods']:
        parts=[r['methods'][key] for r in rows]
        delta=[1-x['score']/max(1,r['methods']['axis']['score']) for r,x in zip(rows,parts,strict=True)]
        print(key,sum(d>0 for d in delta),sum(d<0 for d in delta),
              sum(p.get('pass_increase',0) for p in parts),round(sum(delta)/len(rows),5),
              round(sum(p['duration'] for p in parts),3))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('report',type=Path)
    p.add_argument('models',nargs='+')
    p.add_argument('--limit',type=int,default=140)
    p.add_argument('--endings',default='binary')
    inspect(p.parse_args())
