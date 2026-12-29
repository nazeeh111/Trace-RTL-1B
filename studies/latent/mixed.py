"""Train on speculative commands under two carry representations.

Each command in the less common algebra is matched back to its verified
intervention or supervised with a teacher bill only. Never impute a zero
hardware loss for an unobserved action. The validation set consists of
whole synthetic originals identified before forming programs.
"""
from effects import (library,read,raw,sha,db_open,fetch,stamp,arm,contract,restore,require,
                np,domain,base64,Counter,Path,json,cpu,argparse,grammar,position,code as alternative)
from branchset import dataset as standard,Example,tokens,choose,discretize,arguments
from unittest.mock import patch
import fit_speculate as trainer
import math

legacy=trainer.code


def code():return sha(Path(__file__).read_bytes()+(legacy()+alternative()).encode())


def decode(v):
    d=v['meta']['trace']
    labels={}
    for k,w in d['actions'].items():
        if 'graph' not in w:continue
        require(int(k)==position(w['path']),'action address')
        m=v['metrics'][w['graph']]
        if 'area' not in m:continue
        require(all(math.isfinite(m[t]) for t in ('area','slack')) and m['area']>0,'invalid map')
        labels[int(k)]=(w['price'],m['area'],m['slack'],w['graph'])
    return labels


def sample(row,v,cfg,lib,a):
    w=row['width']
    k=cfg['encoding']
    record=v['meta']
    require(row['digest']==v['parent'] and sha(raw(record))==v['seal'] and
        record['style']==arm(row) and k==record['encoding'],'intervention identity')
    trace=record['trace']
    task=contract(restore(row),record['style'],k,lib)
    ids,q,p,f=domain(task,row,cfg['limit'])
    require(sha(ids.tobytes())==trace['ids'],'different feasible commands')
    buf=base64.b64decode(trace['prices'],validate=True)
    require(sha(buf)==trace['fee'] and len(buf)==len(ids)==trace['count'],'invalid fees')
    y=np.full(len(grammar()),255,np.uint8)
    y[ids]=np.frombuffer(buf,np.uint8)
    obs=decode(v)
    for key,t in obs.items():
        require(q[key,0]>=0 and y[key] in (255,t[0]),'unexpected answer')
        y[key]=t[0]
    valid=y<255
    require((q[valid,0]>=0).all() and (q[valid,0]<=y[valid]).all(),'invalid bound')
    # The swapped pair can occur outside the screened set. Never let any
    # such appended measurement affect the blind validation ordering.
    hold=int(row['digest'][:10],16)%7==0
    rng=np.random.default_rng(int(row['digest'][:12],16))
    if hold:
        feasible=np.flatnonzero(q[:,0]>=0)
        blind=feasible[np.lexsort((rng.random(len(feasible)),q[feasible,0]))][:a.panel]
        small=np.array(list(dict.fromkeys(blind.tolist()+sorted(obs))),np.int64)
        require((y[small]<255).all(),'blind set missing teacher')
        n=len(blind)
    else:
        limited=q.copy()
        limited[~valid,0]=-1
        small,n=choose(limited,y,obs,[],rng,a.programs,False)
    x,g=tokens(task,w,k)
    return Example(v['parent'],x,g,small,q[small],p[small],discretize(f[small]),y[small],obs,
                  hold,n,int(y.min()),w)


def dataset(a,book_path,source):
    fit,dev,sig,totals=standard(a)
    c=Counter(totals)
    book=read(book_path)
    lib=library()
    db=db_open(source)
    cfg=json.loads(db.execute('select config from header').fetchone()[0])
    require(cfg['engine']==alternative() and cfg['technology']==stamp() and
        cfg['book']==sha(raw(book)) and cfg['encoding']==2,'measurement environment')
    hashes=[]
    for i in range(a.first,a.first+a.extra):
        row=book['parts']['train'][i]
        v=fetch(db,(row['digest'],'train',i))
        require(v,'missing intervention '+str(i))
        ex=sample(row,v,cfg,lib,a)
        (dev if ex.hold else fit).append(ex)
        c.update(n=1,dev=ex.hold,programs=len(ex.indices),observed=len(ex.mapped))
        hashes.append([ex.id,sha(ex.teacher.tobytes()),sha(ex.indices.tobytes()),sorted(ex.mapped.items()),
                       ex.hold,v['seal']])
    require(len(set(q.id for q in fit+dev))==len(fit)+len(dev),'repeated parent')
    return fit,dev,sha(raw([sig,cfg,hashes])),dict(c)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('out','book','observations'):p.add_argument(k,type=Path)
    p.add_argument('--method',default='full')
    p.add_argument('--scramble',action='store_true')
    for k,v in dict(width=64,epochs=24,seed=598,batch=6,lr=.003,weight=1.5,stop=0,
                     first=3456,extra=128).items():
        p.add_argument('--'+k,type=type(v),default=v)
    a=arguments(p)
    book,source=a.book,a.observations
    del a.book,a.observations
    with patch.object(trainer,'code',code),patch.object(trainer,'dataset',lambda arg:dataset(arg,book,source)):
        trainer.train(a)
