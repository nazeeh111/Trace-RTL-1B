"""Examples for conditional gate replacement, including failed programs.

No measurement is passed to the action scorer. Before making an edit
the input records only the current circuit, pin values, observations
and the simultaneous effect of forcing one of its wires to 0 and 1.
Wrong instructions *after* a full controller search supervise a separate
head. They are never input features for the proposed intervention.
"""
from mutation_log import (program,library,read,raw,sha,require,db_open,fetch,arm,restore,
                contract,Counter,Network,np,json,Path,argparse,starts,cpu,time,resource,stamp,
                commands,screen,normalize,score,AND,XOR,MUX,WIRE,FEES,DELAY,code as explore)
from measure_edits import protocol,code as hardware
from dataclasses import dataclass
import math,random


def code():return sha(Path(__file__).read_bytes()+(explore()+hardware()).encode())


def bits(x,k):
    return ((np.asarray(x,dtype=np.uint64)[...,None]>>np.arange(k,dtype=np.uint64))&1).astype(np.float32)


def operands(task,net,pins):
    i=task.rel.indices
    m=len(i)
    w=np.array([i.index(j) for j in range(task.rel.n)])
    # Aliases are explicit. Choose the first original control encoding
    # for the embedding only. The interpreter checks every alias.
    return np.asarray([[(x>>int(v))&1 for v in w] for x in pins],np.uint8).reshape(net.q,-1 if net.q else len(w))


def features(task,net,pins,w):
    rel=task.rel
    r=rel.n
    v=net.q+3
    n=v+len(net.rows)
    require(r<=64 and net.q==len(pins) and n<128,'training bounds')
    values=np.zeros((n,2*n+1,r),np.uint8)
    values[1]=10
    values[2]=12
    if net.q:values[3:v]=15*operands(task,net,pins)[:,None,:]
    def forced(i):
        values[i,2*i]=0
        values[i,2*i+1]=15
    for i in range(v):forced(i)
    def read_lit(lit):return values[lit>>1]^(15 if lit&1 else 0)
    kinds=[0,1,2]+[3]*net.q
    depth=[0]*v
    use=np.zeros((n,6),np.float32)
    taps=np.zeros((n,6),np.float32)
    edges=[]
    out_depth=np.zeros(n,np.float32)
    for j,(k,a,b,c) in enumerate(net.rows):
        i=j+v
        x,y=read_lit(a),read_lit(b)
        values[i]=x&y if k==AND else x^y if k==XOR else (~x&y)|(x&read_lit(c))
        forced(i)
        kinds.append(k+4)
        depth.append(DELAY[k]+max(depth[h>>1] for h in (a,b,c)))
        for pos,l in enumerate((a,b,c) if k==MUX else (a,b)):
            op=k+pos if k==MUX else k
            edges.append((l>>1,i,2*op+(l&1)))
            use[l>>1,op]+=1
            use[l>>1,5]+=l&1
    for i,z in enumerate(net.outs):taps[z>>1,2*i+(z&1)]=1.
    for src,dest,t in reversed(edges):out_depth[src]=max(out_depth[src],out_depth[dest]+1)
    structure=np.concatenate([np.eye(7,dtype=np.float32)[kinds],use*.4,taps,
       np.array(depth,np.float32)[:,None]/9.,out_depth[:,None]/6.],1)
    freq=np.bincount(np.array(rel.indices),minlength=r)
    words=bits(task.spec[:,:2],32).reshape(r,-1)
    truth=np.asarray([[t.origin,t.flag,t.transition!=0] for t in rel.rules],np.float32)
    start=np.asarray([[w/32.,16./w,rel.m/5,r/16.,net.q/7.,len(net.rows)/7.,
        rel.style=='steady',rel.style=='blank',rel.encoding/5.] for _ in range(r)],np.float32)
    instruction=np.column_stack([words,truth,start,freq/len(rel.indices)]).astype(np.float32)
    # Exactly two forced values per gate, with no proposed replacement.
    outputs=np.stack([read_lit(i) for i in net.outs])
    low,high=outputs[:,:-1:2],outputs[:,1:-1:2]
    perturbed=np.concatenate([bits(low.transpose(1,2,0),4).reshape(n,r,-1),
            bits(high.transpose(1,2,0),4).reshape(n,r,-1)],2)
    lanes=np.concatenate([bits(values[:,-1],4),perturbed],2)
    require((structure.shape[1],instruction.shape[1],lanes.shape[2])==(21,77,28),'input schema')
    return structure,instruction,lanes,np.asarray(edges,np.int64).reshape(-1,3)


def controls(net,vector,rel):
    return tuple(sum(((vector[u]>>(2+j))&1)<<i for i,u in enumerate(rel.indices)) for j in range(net.q))


def targets(task,net,record,current,measurement,path):
    cmd=commands(net.q,len(net.rows))
    obs,h=screen(task,net,cmd)
    require(sha(obs.tobytes()+h.tobytes())==record['seal'],'intervention changed')
    size=len(cmd)
    data=np.zeros((size,7),np.float32)
    data[:,0]=obs[:,0]/task.rel.n
    measures={}
    if measurement is not None:
        base=measurement['metrics'][measurement['actions']['initial']['graph']]
        for z in measurement['actions'].values():
            if not z['path']:continue
            route=tuple(z['path'])
            m=measurement['metrics'][z['graph']]
            if 'area' in base and 'area' in m and route[:-1]==path:
                measures[route[-1]]=(6.*math.log(base['area']/m['area']),m['slack'])
    for k,q in record['results'].items():
        require(int(k)==q['ways'][0] and all(data[j,0]==1 for j in q['ways']),'illegal solution')
        local=score(q['estimate'])
        optimum=min([local]+[score(z['estimate']) for z in q.get('more',{}).get('results',{}).values()])
        wins=measures.get(k)
        for j in q['ways']:
            data[j,1]=1.
            data[j,2]=8.*math.log(current/local)
            data[j,3]=8.*math.log(current/optimum)
            if wins is not None:data[j,4:7]=1.,*wins
    return data,h


@dataclass
class Instance:
    key:str
    graph:Network
    input:tuple
    targets:object
    support:object
    root:bool

    def choose(self,n,rng):
        pool=np.flatnonzero(self.targets[:,1]>0)
        if not n or len(pool)+n>=len(self.targets):return np.arange(len(self.targets))
        # Keep a representative portion of mistakes that fail very few
        # instructions. Draw the other half independently of support.
        missed=np.flatnonzero(self.targets[:,1]==0)
        rng.shuffle(missed)
        near=missed[self.targets[missed,0].argsort(kind='stable')[::-1]]
        return np.unique(np.concatenate([pool,missed[:n//2],near[:n-n//2]]))


def samples(task,w,key,case,measurement):
    s=case['start']
    origin=score(s['estimate'])
    net=program(s['network'])
    def make(net,pins,record,prev,path):
        x=features(task,net,pins,w)
        y,h=targets(task,net,record,prev,measurement,path)
        return Instance(key,net,x,y,h,not path)
    yield make(net,s['pins'],case['trace'],origin,())
    for k,q in case['trace']['results'].items():
        if 'more' not in q or not q['more']['edits']:continue
        net=program(q['network'])
        yield make(net,controls(net,q['control'],task.rel),q['more'],score(q['estimate']),(k,))


def dataset(a):
    book=read(a.book)
    db,head=protocol(book,a.rollouts)
    lib=library()
    measured=None
    if a.labels:
        measured=db_open(a.observed)
        cfg=json.loads(measured.execute('select config from header').fetchone()[0])
        require(cfg==dict(engine=hardware(),source=head,technology=stamp()),'hardware source')
    fit=[]
    val=[]
    sig=[]
    total=Counter()
    for i in range(a.begin,a.end):
        r=book['parts']['train'][i]
        key=r['digest'],'train',i
        data=fetch(db,key)
        require(data and data['parent']==key[0] and sha(raw(data['cases']))==data['seal'],'rollout '+str(i))
        case,=data['cases']
        m=None
        if i<a.begin+a.labels:
            m=fetch(measured,key)
            require(m and m['parent']==key[0] and m['source']==data['seal'] and
                   m['seal']==sha(raw(m['actions'])),'observed '+str(i))
        hold=int(key[0][:10],16)%7==0
        task=contract(restore(r),arm(r),case['encoding'],lib)
        sig.append([key,data['seal'],sha(raw([m['actions'],m['metrics']])) if m else None,hold])
        seen=0
        for ex in samples(task,r['width'],key[0],case,m):
            y=ex.targets
            total.update(states=1,edits=len(y),positive=int(y[:,1].sum()),labeled=int(y[:,4].sum()),
                  effects=int((y[:,3]>y[:,2]).sum()),usable=int(y[:,1].any()))
            if ex.root:seen+=1
            (val if hold else fit).append(ex)
        require(seen==1,'missing anchor')
        total.update(parents=1,dev=hold)
        if total['parents']%128==0:print(i,dict(total),round(cpu(),2),flush=True)
    require(fit and val and not {v.key for v in fit}&{v.key for v in val},'family overlap')
    return fit,val,sha(raw([head,sig,code()])),dict(total)


def arguments(p):
    for k in ('book','rollouts'):p.add_argument(k,type=Path)
    p.add_argument('--observed',type=Path)
    for k,v in dict(begin=0,end=256,labels=0).items():
        p.add_argument('--'+k,type=int,default=v)
    return p.parse_args()


if __name__=='__main__':
    tr,va,sig,stats=dataset(arguments(argparse.ArgumentParser()))
    print(len(tr),len(va),sig,stats,resource.getrusage(0).ru_maxrss,flush=True)
