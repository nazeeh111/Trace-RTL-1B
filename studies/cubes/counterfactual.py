"""Matched intervention on an intermediate predicate and its continuation.

Observe both current decisions with both downstream programs, keeping the
optimal prefix fixed. The two effects can have opposite signs. All paths
are specified before seeing any area labels. The crossing is sometimes
redundant, which is counted explicitly. Also measure the greedy trajectory
and the best assignment made with full internal specifications.
"""
from components import (config,code as builder,raw,sha,require,np,Path,Counter,load,reconstruct,
                open_db,header,construct,collect,resource,time,argparse,json,sqlite3,zlib)
from relational import tuples
from evaluate_states import (remap,canonical,equivalent,cpu,stamp,code as checker)
from interventions import db_open,validate
from squares import contrasts,mapped


def code():return sha(Path(__file__).read_bytes()+(builder()+checker()).encode())


def named(rec,indices):
    return tuples([choices[j] for choices,j in zip(rec['menus'],indices,strict=True)])


def suffix(mats):
    costs=[np.zeros(1,dtype=np.int64)]
    actions=[]
    for v in reversed(mats):
        step=v+costs[-1][None,:]
        costs.append(step.min(1))
        actions.append(step.argmin(1))
    return list(reversed(costs)),list(reversed(actions))


def decisions(rec):
    opt=rec['chosen']
    mats=[np.array(x,np.int32) for x in rec['local']]
    costs,nxt=suffix(mats)
    greedy=[0]
    events=[]
    for i,z in enumerate(mats):
        greedy.append(int(z[greedy[-1]].argmin()))
        old=opt[i+1]
        local=z[opt[i]]
        total=local+costs[i+1]
        require(total.min()==total[old],'bad costs')
        if len(local)<=1:continue
        choices=np.flatnonzero(local==local.min())
        # Strongest possible continuation for the cheapest alternative.
        ids=[int(v) for v in choices if v!=old]
        if not ids:ids=[int(i) for i in local.argsort(kind='stable') if i!=old][:1]
        new=min(ids,key=lambda j:(total[j],j))
        excess=int(local[old]-local[new])
        regret=int(total[new]-total[old])
        forced=excess>0 and regret>0
        events.append((forced,excess>0,regret,excess,-i,new))
    plans=dict(optimum=named(rec,opt),greedy=named(rec,greedy))
    require(events and costs[0].item()==rec['best'],'optimality')
    forced,rise,delta,excess,j,alt=max(events)
    j=1-j
    route=opt[:j]+[alt]
    for a in nxt[j:]:route.append(int(a[route[-1]]))
    def join(first,last):
        return named(rec,first[:j+1]+last[j+1:])
    plans.update(start=join(route,route),choice=join(opt,route),
                 continuation=join(route,opt),both=join(opt,opt))
    return plans,dict(forced=bool(forced),rise=bool(rise),regret=delta,immediate=excess,cut=j,
                  alternate=route,steps=len(mats),disagreements=sum(a!=b for a,b in zip(route,opt,strict=True)))


def proposals(record,baseline):
    plans,report=decisions(record)
    if baseline is not None:
        plans['complete']=named(baseline,baseline['chosen'])
        plans['myopic']=decisions(baseline)[0]['greedy']
    return plans,report


def generated(c,plans,effort):
    pool={}
    ledger={}
    for k,v in plans.items():
        g,q=construct(c,v,effort)
        ledger[k]=dict(program=v,result=q)
        pool[q['hash']]=g
    origin=canonical(c)
    digest=sha(origin.binary())
    cases=equivalent(c,[*pool.values(),origin])
    return ledger,pool,digest,cases


NAMES=('start','choice','continuation','both')


def contrast(r):
    out={}
    h=r['measurements']
    distinct=set()
    for label in ('units','aig','area'):
        x=[]
        for name in NAMES:
            q=r['decisions'][name]['result']
            value=mapped(h[q['hash']]) if label=='area' else q[label]
            distinct.add(q['hash'])
            x.append(value)
        if all(x):out[label]=dict(values=x,delta=contrasts(x))
    return dict(out,unique=len(distinct))


def observe(c,r,baseline,effort):
    start=time.monotonic()
    tick=cpu()
    plans,rep=proposals(r,baseline)
    ds,pool,src,count=generated(c,plans,effort)
    require(ds['both']['result']==r['result'],'wrong path')
    require(ds['greedy']['result']['units']==r['greedy'] and
            ds['start']['result']['units']==r['best']+rep['regret'],'wrong continuation')
    if baseline:require(ds['complete']['result']==baseline['result'],'wrong total')
    seal=sha(raw(ds))
    proposal_cpu=cpu()-tick
    t=cpu()
    metrics,nonactive=remap(c,pool)
    item=dict(sealed=seal,decisions=ds,intervention=rep,origin=src,bdd=count,measurements=metrics,
              constants=nonactive,prepare=proposal_cpu,remap=cpu()-t,cpu=cpu()-tick,wall=time.monotonic()-start)
    item.update(contrast=contrast(item))
    return item


def setup(a):
    book=load(a.book)
    db=open_db(a.teacher)
    cfg=header(db)
    require(cfg['free'] and cfg['version']==builder() and cfg['manifest']==sha(raw(book)),'teacher')
    base=None
    if a.baseline:
        base=open_db(a.baseline)
        require(header(base)==dict(cfg,free=False),'control')
    return book,db,base,dict(teacher=cfg,control=bool(base),version=code(),mapping=stamp())


def get(db,key):
    if db is None:return
    s=db.execute('select data from cases where part=? and idx=? and key=?',key).fetchone()
    require(s is not None,'missing parent '+str(key[:2]))
    return json.loads(zlib.decompress(s[0]))


def replay(item,c,r,b,effort):
    require(item['sealed']==sha(raw(item['decisions'])),'seal')
    plans,rep=proposals(r,b)
    arms,pool,src,count=generated(c,plans,effort)
    require(sha(raw(arms))==item['sealed'] and item['intervention']==rep and
            item['origin']==src and item['bdd']==count and
            set(item['measurements'])==set(pool) and item['contrast']==contrast(item),
            'counterfactual mismatch')
    return pool


def run(a):
    book,db,base,settings=setup(a)
    out=db_open(a.out,settings if not a.audit else None)
    validate(out,settings)
    effort=settings['teacher']['effort']
    print('protocol',sha(raw(settings)))
    counter=Counter()
    for j,row in enumerate(book['parts'][a.part][:a.end]):
        if j%a.lanes!=a.lane:continue
        key=(a.part,j,row['digest'])
        q=out.execute('select item from attempts where fold=? and idx=? and parent=?',key).fetchone()
        if q:
            item=json.loads(zlib.decompress(q[0]))
            if a.audit:replay(item,reconstruct(row),get(db,key),get(base,key),effort)
        else:
            require(not a.audit,'missing observation')
            item=observe(reconstruct(row),get(db,key),get(base,key),effort)
            blob=zlib.compress(raw(item),3)
            with out:out.execute('insert into attempts(fold,idx,parent,item) values(?,?,?,?)',(*key,blob))
        h=item['measurements']
        info=item['contrast']
        counter.update(n=1,cpu=item['cpu'],maps=len(h),wall=item['wall'],prepare=item['prepare'],
            forced=item['intervention']['forced'],distinct=info['unique']==4,failed=sum(not mapped(v) for v in h.values()))
        if 'area' in info:
            d=info['area']['delta']
            counter.update(clean=1,strict=d['strict'],rise=d['delayed'],win=d['beneficial'])
        if counter['n']<=2 or counter['n']%25==0:print(j,dict(counter),flush=True)
    print('finish',dict(counter),'peak_kib',resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('book','teacher','out'):p.add_argument(key,type=Path)
    p.add_argument('--baseline',type=Path)
    p.add_argument('--part',choices=['train','selection'],default='selection')
    p.add_argument('--audit',action='store_true')
    for k,v in dict(lane=0,lanes=1,end=10000).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    require(0<=a.lane<a.lanes and a.end>0,'range')
    run(a)
