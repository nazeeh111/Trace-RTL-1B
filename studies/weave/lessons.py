"""Label the same live state by immediate and retained future changes.

At a visited node each measured child supplies an immediate contrast.
Back up the best *observed* complete descendant under each child,
including the child itself. No claim of global optimality follows from
this backup. An absent observation remains masked. Every data split is
made on original parents, before any of these paths are produced.
"""
from author import (Task,Relation,restore,Analyzer,GATES,STOP,WIDTH,COUNT,
                library,load,require,np,torch,sha,raw,cpu,time,random,Counter,
                Path,dataclass,db_open,json,math,batch,options,code as observer)
from consequence import fetch,source,protocol,code as records
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+(observer()+records()).encode())


@dataclass
class State:
    obs:object
    edges:object
    target:object
    weight:float
    depth:int
    measured:bool
    leader:int


def proxy(q):
    return {tuple(z['gates']):float(z['score'][0]) for z in q['paths']}


def mapped(record):
    result={}
    for name,trial in record['data']['actions'].items():
        if trial['path'] is None:continue
        v=record['metrics'][trial['graph']]
        if 'area' not in v:continue
        area=v['area']
        result[tuple(trial['path'])]=area*(1.+min(2.,1.7*max(0.,-v['slack'])))
    return result


def alternatives(sensor,cost,parent,method,seed,measured=False):
    children=defaultdict(list)
    for path in cost:
        if path and path[:-1] in cost:children[path[:-1]].append(path)
    if () not in children:return []
    # All legal observed paths produce an implementation. Stopping at
    # the current state realizes its own endpoint and spends no edits.
    floor={}
    for path in sorted(cost,key=len,reverse=True):
        floor[path]=min([cost[path]]+[floor[u] for u in children.get(path,())])
    best=min((p for p in cost if all(p[:i] in cost for i in range(1,len(p)))),
                  key=lambda p:(cost[p],len(p),p))
    cases=[]
    for path,desc in children.items():
        if not all(path[:i] in cost for i in range(1,len(path))):continue
        is_root=int(not path)
        on_path=best[:len(path)]==path
        if method=='imitate' and not on_path:continue
        when=len(path)
        if when>=WIDTH:continue
        state=sensor.observe(path)
        actions=[STOP]+[k[-1] for k in desc]
        norm=cost[path]
        def utility(x):
            require(x>0 and norm>0,'measurement')
            return max(-7.,min(7.,math.log(norm/x)*16.))
        scores=[[0.,0.]]+[[utility(cost[u]),utility(floor[u])] for u in desc]
        if method=='shuffled':
            rng=random.Random(str(seed)+parent+repr(path))
            ids=list(range(1,len(scores)))
            rng.shuffle(ids)
            scores=[scores[0]]+[scores[j] for j in ids]
        if method=='immediate':scores=[[x,x] for x,y in scores]
        if method=='imitate':winner=actions.index(best[when] if when<len(best) else STOP)
        else:winner=max(range(len(scores)),key=lambda i:scores[i][1])
        wt=1. if is_root else .7 if on_path else .12
        if measured:wt*=2.
        require(len(set(actions))==len(actions) and state.valid[actions].all(),'observed illegal gate')
        cases.append(State(state,np.asarray(actions,np.int64),np.asarray(scores,np.float32),wt,
                  when,measured,winner))
    return cases


def arm(record,r,i):
    require(record and record['data']['parent']==r['digest'] and
                  record['seal']==sha(raw(record['data'])),'unsealed paths '+str(i))
    return record['data']


def dataset(a):
    lib=library()
    parents=load(a.book)
    cfg,d=source(parents,a.traces)
    physical=None
    if a.observed:
        require(a.feedback is not None and 0<a.observed<=a.end,'inconsistent measurements')
        physical=db_open(a.feedback)
        test=json.loads(physical.execute('select config from header where idx=0').fetchone()[0])
        require(test==protocol(cfg,'bk'),'wrong feedback source')
    rows=[[],[]]
    identities=[]
    y=Counter()
    for i,r in enumerate(parents['parts']['train'][:a.end]):
        key=r['digest'],'train',i
        entry=fetch(d,key)
        q=arm(entry,r,i)
        hold=int(r['digest'][:10],16)%11==0
        sensor=Analyzer(Task(Relation(restore(r),q['style']),lib),r['width'])
        require(q['style']==options(r),'style')
        method=a.method if not hold else 'joint'
        branches=alternatives(sensor,proxy(q),r['digest'],method,a.seed)
        msign=None
        if i<a.observed:
            receipt=fetch(physical,key)
            require(receipt and receipt['seal']==sha(raw(receipt['data'])) and
                           receipt['parent']==r['digest'] and receipt['source']==entry['seal'],
                           'missing feedback '+str(i))
            actual=mapped(receipt)
            msign=sha(raw([receipt['seal'],receipt['metrics']]))
            hardware=alternatives(sensor,actual,r['digest'],method,a.seed,True)
            if hold or a.method!='no-feedback':branches.extend(hardware)
        identities.append([r['digest'],entry['seal'],msign,hold])
        rows[hold].extend(branches)
        if not hold:
            y.update(parents=1,states=len(branches),mapped=sum(s.measured for s in branches),
             choices=sum(len(s.edges) for s in branches),positive=sum(s.leader!=0 for s in branches),
             delayed=sum(s.leader!=0 and s.target[s.leader,0]<0<s.target[s.leader,1] for s in branches))
    require(len(identities)==a.end and all(rows),'empty train or validation')
    return *rows,sha(raw(identities)),{k:int(v) for k,v in y.items()}


def pack(group):
    n=len(group)
    cap=max(len(v.edges) for v in group)
    actions=np.full((n,cap),STOP,np.int64)
    alive=np.zeros((n,cap),bool)
    target=np.zeros((n,cap,2),np.float32)
    for j,v in enumerate(group):
        k=len(v.edges)
        actions[j,:k]=v.edges
        target[j,:k]=v.target
        alive[j,:k]=1
    weights=torch.tensor([v.weight for v in group],dtype=torch.float32)
    labels=torch.tensor([v.leader for v in group],dtype=torch.long)
    return (batch([v.obs for v in group]),torch.from_numpy(actions),torch.from_numpy(alive),
            torch.from_numpy(target),weights,labels)

