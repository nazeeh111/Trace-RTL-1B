"""Counterfactual supervision for whole readout programs.

Only sign, logic, exact inverse masks and the instruction truth tables
are visible at inference. No queries to synthesis are needed to obtain
the features. Price vectors, counterfactual continuations, measured
examples and target maps are kept separately.
"""
from foldout import (read,checked,Program,library,db_open,fetch,raw,sha,require,np,Counter,
          space,PATHS,tables,decode,restore,cpu,stamp,Path,json,random,argparse,resource,
          code as measurements)
from reverse import native,pointers,words,HERE,ct,CODES,lru_cache,dataclass,Relation
import math


def code():return sha(Path(__file__).read_bytes()+(HERE/'project.cpp').read_bytes()+measurements().encode())


def bits(a):
    return np.unpackbits(np.ascontiguousarray(a).view(np.uint8),axis=-1,bitorder='little').astype(np.float32)


@lru_cache(1)
def separate():
    f=ct.CDLL(str(HERE/'_project.so')).separate
    f.argtypes=[ct.c_int]*2+[ct.c_void_p]*5
    f.restype=ct.c_int
    return f


@lru_cache(1)
def clocks():
    return np.array(CODES,np.int32)


def options(rel,codes):
    rules=tuple(sorted({(t.transition,t.emit) for t in rel.values}))
    table=np.array(rules,np.int32)
    data=words()
    pool=[]
    for k in codes:
        idx=np.empty(len(data),np.int32)
        n=native().filter(len(table),len(data),*pointers(table,clocks()[k],data,idx))
        require(n>0,'ineligible instruction set')
        pool.append(idx[:n].copy())
    enc=np.concatenate([np.full(len(u),k,np.int32) for k,u in zip(codes,pool,strict=True)])
    return enc,np.concatenate(pool)


def roles(rel,w):
    rows=rel.values
    distinct=set(rows)
    needed=sorted({(t.transition,t.emit) for t in rows})
    roles=np.array(needed,np.int32)
    # No observation on any implementation or descendant is used.
    pulse=np.array([[(t.transition,t.emit)==pair for t in rows] for pair in needed],np.float32)
    flips=np.zeros(len(pulse))
    for j in range(rel.m):
        flips+=np.mean(pulse!=pulse[:,np.arange(len(rows))^(1<<j)],1)
    start=np.array([t.origin for t in rows],np.float32)
    flags=np.array([t.flag for t in rows],np.float32)
    freq=pulse.sum(1)
    obs=np.column_stack([bits(roles.astype(np.uint8)),freq/len(rows),flips,flags@pulse.T/freq,
               start@pulse.T/freq,(roles[:,0]!=0).astype(np.float32)]).astype(np.float32)
    state=np.array([w/32,16/w,rel.m/4,len(distinct)/12,len(roles)/12,start.mean(),
          flags.mean(),float(flags.any()),np.mean(roles[:,0]!=0),flips.mean()],np.float32)
    return roles,obs,state


def features(enc,ids,roles,obs,state):
    k=len(enc)
    n=len(roles)
    require(0<k<=400000 and 0<n<=96,'bounds')
    charges,spans=tables()
    signals=words()[ids]
    alphabet=clocks()[enc]
    legal=np.empty((k,n,6),np.uint32)
    pins=np.empty((k,n,3),np.uint16)
    require(separate()(n,k,*pointers(roles,alphabet,signals,legal,pins))==0,'invalid projections')
    support=np.column_stack([np.eye(len(CODES),dtype=np.float32)[enc],spans[ids]/4,
              charges[ids]/15,bits(signals),np.broadcast_to(state,(k,len(state)))]).astype(np.float32)
    # Intersection of *projected* requirements across all instructions.
    # This is a necessary test for a fixed truth table on a signal.
    common=np.bitwise_and.reduce(pins,axis=1)
    occupied=np.bitwise_or.reduce(pins,axis=1)
    fixed=(np.bitwise_count(pins)==1)
    nways=np.bitwise_count(pins)
    extra=np.column_stack([bits(common),bits(occupied),fixed.mean(1),nways.mean(1)/16.,
              nways.min(1)/16.,(legal!=0).sum((1,2))/(6*n)])
    features_=np.column_stack([support,extra]).astype(np.float32)
    # Data rows remain coupled through a shared instruction, state
    # interpretation and control. Preserve whole alternatives in the
    # four bytes instead of treating them as four independent choices.
    terms=np.concatenate([np.broadcast_to(obs,(k,*obs.shape)),bits(pins),bits(legal),
                (legal!=0).astype(np.float32)],2)
    require(features_.shape==(k,258) and terms.shape==(k,n,267),'feature schema')
    return features_,terms


@dataclass
class Design:
    parent:str
    role:tuple
    enc:object
    ids:object
    root:object=None
    alternate:object=None
    table:object=None
    outcomes:object=None

    def size(self):return len(self.enc)

    def sample(self,rng,total):
        if not total or total>=self.size():return np.arange(self.size())
        # Include all valuable cost quantiles, especially the ones with
        # recorded descendants. The test-time population is always intact.
        priority=self.root+rng.random(self.size())*.4
        reserved=np.argpartition(priority,10)[:10]
        random_=rng.choice(self.size(),size=total,replace=False)
        return np.unique(np.concatenate([self.alternate,reserved,random_]))

    def describe(self,idx):
        return features(self.enc[idx],self.ids[idx],*self.role)


def blank(values,w,codes=(0,2,1)):
    rel=Relation(values,'free')
    enc,ids=options(rel,codes)
    return Design('',roles(rel,w),enc,ids)


def record(r,roll,measurement,codes):
    item=blank(restore(r),r['width'],codes)
    price,spans=tables()
    values=roll['actions']
    item.parent=r['digest']
    require(item.parent==roll['parent'] and sha(raw(values))==roll['seal']
            and [v['encoding'] for v in values]==list(codes),'actions')
    prior=[]
    addresses=[]
    covers=[]
    seen=0
    for item_ in values:
        k=item_['encoding']
        ids=item.ids[item.enc==k]
        require(sha(ids.tobytes())==item_['mask'],'root indices')
        costs=decode(item_['raw'],len(ids))+price[ids]
        prior.append(costs)
        for attempt in item_['play']:
            x=attempt['id']
            j=int(np.searchsorted(ids,x))
            require(ids[j]==x,'readout id')
            f=decode(attempt['trace'],len(PATHS))
            require(f[0]+price[x]==costs[j],'choice mismatch')
            covers.append(np.where(f<0,-1,f+price[x]))
            addresses.append(seen+j)
        seen+=len(ids)
    item.root=np.concatenate(prior).astype(np.float32)
    item.alternate=np.array(addresses)
    item.table=np.stack(covers).astype(np.float32)
    item.outcomes=[]
    if measurement is not None:
        a=measurement['actions']
        m=measurement['metrics']
        require(measurement['parent']==item.parent and measurement['source']==roll['seal']
                and measurement['seal']==sha(raw(a)),'map identity')
        root=m[a['static']['graph']]
        if 'area' in root:
            distinct=set()
            for q in a.values():
                if 'index' not in q:continue
                tag=q['encoding'],q['index'],q['command']
                if tag in distinct:continue
                distinct.add(tag)
                v=m[q['graph']]
                if 'area' not in v:continue
                indices=np.flatnonzero((item.enc==tag[0])&(item.ids==tag[1]))
                slot,=indices
                where,=np.flatnonzero(item.alternate==slot)
                require(item.table[where,tag[2]]==q['charge']+q['fee'],'charge')
                item.outcomes.append((int(slot),tag[2],6*math.log(v['area']/root['area']),v['slack']))
    return item


def dataset(a):
    b=read(a.book)
    src,h=checked(b,a.data)
    target=None
    if a.labels:
        target=db_open(a.maps)
        setup=json.loads(target.execute('select config from header').fetchone()[0])
        require(setup==dict(engine=measurements(),source=h,tree='bk',technology=stamp()),'wrong targets')
    seen=Counter()
    sig=[]
    fit=[]
    test=[]
    for i in range(a.begin,a.end):
        r=b['parts']['train'][i]
        key=r['digest'],'train',i
        v=fetch(src,key)
        require(v,'missing program '+str(i))
        m=None
        if i<a.begin+a.labels:
            m=fetch(target,key)
            require(m,'missing mapping '+str(i))
        d=record(r,v,m,h['codes'])
        validation=int(r['digest'][:10],16)%7==0
        sig.append([d.parent,validation,v['seal'],d.outcomes])
        (test if validation else fit).append(d)
        seen.update(n=1,dev=validation,roots=len(d.root),states=len(d.alternate),
                  steps=d.table.size,cover=int((d.table>=0).sum()),mapped=len(d.outcomes),
                  correctable=bool(np.where(d.table<0,np.inf,d.table).min()<d.root.min()))
        if seen['n']%128==0:print('parents',seen['n'],dict(seen),round(cpu(),3),flush=True)
    require(fit and test and not {x.parent for x in fit}&{x.parent for x in test},'contamination')
    return fit,test,dict(seen),sha(raw([code(),h,sig]))


def args(p):
    for k in ('book','data'):p.add_argument(k,type=Path)
    p.add_argument('--maps',type=Path)
    for k,v in dict(begin=0,end=192,labels=0).items():p.add_argument('--'+k,type=int,default=v)
    return p.parse_args()


if __name__=='__main__':
    a=args(argparse.ArgumentParser(description=__doc__))
    fit,test,size,digest=dataset(a)
    print(size,digest,flush=True)
    for q in fit[:8]:
        x,term=q.describe(np.arange(q.size()))
        print(x.shape,term.shape,round(cpu(),4),resource.getrusage(0).ru_maxrss,flush=True)
