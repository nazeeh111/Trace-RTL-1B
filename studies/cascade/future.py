"""Two substitutions at a local optimum, including locally expensive starts.

For each inspected first production, optimize the next action exactly
inside the available intervention budget. Keep non-increasing and
increasing branches separately. The price is still a gate surrogate.
All downstream measurements are withheld until trajectories are frozen.
"""
from encode import inflate,require,code as sensor,ints,np,Path,Counter,pack,unpack,load,spec,verify,connect,sha,raw
import time,argparse,resource


def code():return sha(Path(__file__).read_bytes()+sensor().encode())


def score(f,p):
    state=np.zeros(f.m)
    state[p]=1.
    return f.demand(state)[0]


def decisions(f,p,max_first=32,max_second=512):
    info,_,changes=f.explore(p,limit=200000)
    value,delay=info[0,:2].tolist()
    first=changes[0]
    index=f.level()
    use=first[:,0]>=0
    use[p]=False
    ids=np.flatnonzero(use)
    counts=Counter()
    results=[]
    best={}
    # Alternate close moves and moves with additional reuse potential.
    # Analyze the same set of pivots for every diagnostic.
    fanin=np.bincount(f.dep,minlength=f.n)
    scale=np.log1p(fanin)
    share=np.bincount(np.repeat(np.arange(f.m),np.diff(f.rows)),
                      weights=scale[f.dep],minlength=f.m)
    cand=np.concatenate([ids[np.argsort(z[ids],kind='stable')][:max_first,None]
                         for z in [first[:,0],first[:,0]-.8*share,
                                   first[:,0]+1.8*first[:,1],-share]],axis=1).ravel()
    for a in list(dict.fromkeys(cand.tolist()))[:max_first]:
        i=int(index[a])
        q=p.copy()
        q[i]=a
        # Keep the first move fixed. Exclude undo actions that merely
        # restore the original optimum. Retain legal contingent rewrites
        # even on a predicate first introduced in this branch.
        costs,_,after=f.explore(q,limit=max_second+1,seed=a+317)
        counts['second']+=int(costs[0,2])-1
        after=after[0]
        require(np.array_equal(costs[0,:2],first[a]),'inconsistent cost replay')
        live=after[:,0]>=0
        live[q]=False
        live[index==i]=False
        if not np.any(live):continue
        keys=np.flatnonzero(live)
        z=keys[np.lexsort((keys,after[keys,1],after[keys,0]))[0]]
        j=int(index[z])
        later=q.copy()
        later[j]=z
        inc=int(first[a,0])-value
        label='rise' if inc>0 else 'flat'
        final,depth=after[z].tolist()
        before=int(first[a,0])
        tag=(final,depth,before,int(first[a,1]),a,int(z))
        isolated=int(first[z,0]) if first[z,0]>=0 else value
        # An explicit witness of synergy requires neither single edit
        # to be cheaper and both edits together to be strictly cheaper.
        record=[i,a,j,int(z),before,isolated,final,int(first[a,1]),depth]
        require(i!=j,'duplicate edit')
        results.append(record)
        counts.update(tried=1,up=inc>0,synergy=before>=value and isolated>=value and final<value)
        for key in (label,'all'):
            if key not in best or tag<best[key][0]:best[key]=(tag,len(results)-1)
    trials=np.asarray(results,np.int32).reshape(-1,9)
    summary=dict(counts,base=value,delay=delay,first=int(info[0,2]),selected={})
    for key,(tag,i) in best.items():
        early,late=force(p,trials[i])
        require(score(f,early)==trials[i,4] and score(f,late)==trials[i,6],'wrong jump price')
        singleton=p.copy()
        singleton[trials[i,2]]=trials[i,3]
        require(score(f,singleton)==trials[i,5],'incorrect isolated price')
        summary['selected'][key]=i
    return trials,summary


def force(p,example):
    i,a,j,b=example[:4]
    left=p.copy()
    left[i]=a
    both=left.copy()
    both[j]=b
    return left,both


def exercise(a):
    book=load(a.book)
    db=connect(a.data)
    verify(db,spec(book))
    stats=Counter()
    tic=time.process_time()
    for i,blob in db.execute("select idx,arrays from sample where fold=? and idx<? order by idx",
                             (a.part,a.limit)).fetchall():
        if blob is None:continue
        data=unpack(blob)
        p=data['last0']
        f=inflate(data)
        trials,event=decisions(f,p,a.steps)
        value=event['base']
        best={k:int(trials[j,6]) for k,j in event['selected'].items()}
        flat=min(value,best.get('flat',value))
        full=min(flat,best.get('rise',value))
        stats.update(cases=1,anchor=value,flat=flat,total=full,better=full<value,
                     needs_jump=full<flat,trials=event.get('tried',0),
                     interventions=event['first']+event['second'],examples=event.get('synergy',0))
        if i<2 or i%40==39:print(i,event.get('tried'),value,best,dict(stats),flush=True)
    print('summary',dict(stats),'cpu',time.process_time()-tic,'max',resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','data'):p.add_argument(k,type=Path)
    p.add_argument('--part',choices=['train','selection'],default='selection')
    p.add_argument('--limit',type=int,default=138)
    p.add_argument('--steps',type=int,default=32)
    exercise(p.parse_args())

