"""Write substitutions and recompile their control assignments.

The neural pass sees the unmodified circuit only. During deployment,
materialize neither the exact intervention matrix nor any measured utility.
A query is charged even if the proposed action fails a Boolean test or
merely reproduces the start.
"""
from mutation_log import (Network,raw,sha,require,composition,cpu,time,argparse,np,Counter,
      lru_cache,json,reference,outcome,resource,random,stamp,fetch,zlib,db_open,restore,
      starts,read,library,Path,AND,XOR,MUX,WIRE,FEES,DELAY,commands,screen,normalize,
      bind,contract,arm,static,Relation,Task,generate,gate_seeds,GATES,score,complete,program,
      prepare,code as semantics)
from programmer import (torch,load,pack,Instance,features,code as architecture)
from fit_programmer import policy,code as trainer
from cone_data import controls
from types import SimpleNamespace


def code():return sha(Path(__file__).read_bytes()+(trainer()+semantics()).encode())


def signature(net,cmd):
    # Lower estimated savings first. One gate may become redundant even
    # if several consumers use it. Ignore unobservable controller cost.
    base=net.q+3
    incoming=cmd[:,0]
    op=cmd[:,1]
    a=cmd[:,2]>>1
    b=cmd[:,3]>>1
    use=np.zeros(base+len(net.rows),np.int32)
    d=[0]*base
    for k,x,y,z in net.rows:
        for j in (x,y,z) if k==MUX else (x,y):use[j>>1]+=1
        d.append(DELAY[k]+max(d[t>>1] for t in (x,y,z)))
    for v in net.outs:use[v>>1]+=1
    d=np.asarray(d)
    old=np.asarray([FEES[z[0]] for z in net.rows])[incoming]
    cost=np.asarray(FEES+(0,))[op]-old
    delay=np.asarray(DELAY+(0,))[op]+np.maximum(d[a],d[b])-d[incoming+base]
    # Penalize fully constant replacements and excessive new fanout.
    none=(a==0)|((a>=3)&(a<base))
    dead=(op==WIRE)&none
    return -.75*cost-.3*delay-.08*use[a]-.08*use[b]-5*dead


class Writer:
    def __init__(self,src,precision='auto'):
        self.model,info=load(src,precision)
        self.params=SimpleNamespace(**info['training'])
        self.meta=dict(sha=sha(Path(src).read_bytes()),precision=precision,
                     code=code(),train=self.params.engine)

    @torch.inference_mode()
    def __call__(self,task,net,pins,w):
        entry=Instance('',net,features(task,net,pins,w),None,None,True)
        ids=np.arange(len(commands(net.q,len(net.rows))))
        output=self.model(*pack([entry],[ids]))
        p=policy(output,self.params)
        require(torch.isfinite(p).all(),'bad scores')
        return p.numpy()


def ordered(task,net,pins,w,actor,seed):
    cmd=commands(net.q,len(net.rows))
    if actor=='random':value=np.random.default_rng(seed).random(len(cmd))
    elif actor in ('cheap','sweep'):value=signature(net,cmd)
    else:value=actor(task,net,pins,w)
    return value.argsort(kind='stable')[::-1].copy()


def moves(task,net,pins,w,actor,cap,seed,bindmode,skip=()):
    if not net.rows:return [],dict(requests=0,compatible=0,emitted=0)
    cmd=commands(net.q,len(net.rows))
    start=cpu()
    rank=ordered(task,net,pins,w,actor,seed)
    if actor!='sweep':rank=rank[:cap]
    ready=cpu()
    data,_=screen(task,net,cmd[rank])
    compatible=np.flatnonzero(data[:,0]==task.rel.n)
    seen={net,*skip}
    options=[]
    for j in compatible:
        id_=int(rank[j])
        q=normalize(net,cmd[id_])
        if q in seen:continue
        seen.add(q)
        block,record=complete(task,q,w,bindmode)
        note=dict(record,action=id_,rank=int(j),token=cmd[id_].tolist(),
                 network=q.state(),cost=score(record['estimate']))
        options.append((block,q,note))
    return options,dict(requests=len(rank),compatible=len(compatible),emitted=len(options),
                          opinion=ready-start,finish=cpu()-ready)


def search(task,block,net,pins,w,actor,seed,cap=3,rounds=2,bindmode='smooth',next_='first'):
    # Include the entire first and second wave, even if an adverse
    # first step has a worse structural score than the start.
    require(cap>=1 and 1<=rounds<=6 and next_ in ('first','proxy'),'search bounds')
    live=net
    visited=set()
    log=[]
    programs=[]
    paths=[]
    for i in range(rounds):
        options,stat=moves(task,live,pins,w,actor,cap,seed+i,bindmode,visited)
        record=dict(events=stat,offers=[note for b,k,note in options])
        log.append(record)
        visited.add(live)
        if not options:break
        for b,k,note in options:
            programs.append((b,dict(note,prefix=paths.copy(),step=i)))
            visited.add(k)
        index=0
        if next_=='proxy' or actor=='sweep':
            index=min(range(len(options)),key=lambda j:options[j][2]['cost'])
        record['continued']=index
        _,live,note=options[index]
        pins=controls(live,note['control'],task.rel)
        paths.append(note['action'])
    return programs,log


def literal_first(programs):
    # If the first issued command failed, no later attempt can take
    # its place in the first-attempt column.
    if programs and programs[0][1]['step']==0 and programs[0][1]['rank']==0:return programs[0]
    return None


def create(task,w,lib,actor,*,limit=5,cap=3,rounds=2,seed=716,bindmode='smooth',next_='first'):
    root=prepare(task,w,lib,limit)
    if root is None:return None,[],[]
    net,b,note=root
    from schema import rebuild
    _,pins=rebuild(b,task.rel.m)
    offers,history=search(task,b,net,pins,w,actor,seed,cap,rounds,bindmode,next_)
    return (b,note),offers,history
