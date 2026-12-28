"""Critique the model on the prefixes it actually constructs.

The first critic only sees the inexpensive symbolic beam. Across 4
stages, measure its optimistic proposals and collect alternative acts
from the same states using incompatible priors. Refit on this pool. The
model used to choose the acts stays frozen for the entire collection.
There is no collection from evaluation or transfer circuits.
"""
from lookahead import (Task,Relation,GATES,options,restore,library,load,sha,raw,
           require,decode,cpu,time,oracle,torch,np,json,zlib,Counter,branch_obs,
           root,db_open,recover,fetch,resource,argparse,Path,random,shortlist,
           code as walker)
from rollout import material,static,composition
import base64


def code():return sha(Path(__file__).read_bytes()+walker().encode())


def config(book,weights,a):
    return dict(book=sha(raw(book)),engine=code(),policy=weights,
               active=a.active,checks=a.checks,depth=a.depth)


def elect(paths,y,pred,n,m,rng):
    """Force hard negatives and diverse off-policy acts into every step."""
    proxy,goal,area,delay=pred.T
    cost=.42*y[:,0]
    mix=.5*(area+proxy)
    opportunity=goal-proxy
    floor=.42*(y[:,0]-y[:,1]+y[:,2])
    all_scores=[goal,cost,proxy,mix+opportunity,area,proxy+opportunity*.35,
        cost+opportunity,area+.22*delay,.5*(cost+floor),cost*.7+proxy*.3,
        proxy+np.clip(area-proxy,-1.1,1.1),opportunity+.43*cost]
    ids=[]
    keys=set()
    def push(i):
        if i in ids:return False
        ids.append(i)
        keys.add(tuple(y[i,3:9]))
        return True
    order=[np.argsort(v,kind='stable')[:max(m*2,20)] for v in all_scores]
    for ranking in order:
        for j in ranking:
            if tuple(y[j,3:9]) not in keys:
                push(j)
                break
        if len(ids)>=m-2:break
    for ranking in order:
        for j in ranking:
            if push(j):break
        if len(ids)>=m-2:break
    # Include acts increasingly outside the region scored by any rule.
    if len(ids)<m:
        top=list(set(int(x) for rank in order for x in rank)-set(ids))
        take=min(len(top),m-len(ids)-1)
        for j in rng.sample(sorted(top),take):push(j)
    if len(ids)<m:
        for j in rng.sample(range(len(pred)),min(len(pred),m)):
            push(j)
            if len(ids)>=m:break
    return ids[:n],ids[:m]


def explore(task,r,net,a):
    active=[root(task)]
    opened=[active[0]]
    chosen=[]
    ledger=[]
    counts=[]
    width=r['width']
    rng=random.Random('closed.2.'+r['digest'])
    for step in range(a.depth):
        count,b=branch_obs(task,width,active)
        paths,y,x,f=b
        require(len(paths)>0,'no continuation')
        with torch.no_grad():pred=net(torch.from_numpy(f)).numpy()
        require(np.isfinite(pred).all(),'nonfinite forecast')
        keep,examine=elect(paths,y,pred,a.active,a.checks,rng)
        def item(j):return decode(tuple(paths[j].tolist()),y[j])
        active=[item(j) for j in keep]
        chosen.append([v.path for v in active])
        opened.extend(item(j) for j in examine)
        counts.append((count,len(y)))
        ledger.append(dict(indices=list(map(int,examine)),
                     leaders=[int(k) for k in pred.argmin(0)]))
    return opened,chosen,counts,ledger


def visit(r,lib,net,a):
    task=Task(Relation(restore(r),options(r)),lib)
    t=cpu()
    q,picked,counts,ledger=explore(task,r,net,a)
    rollout=cpu()-t
    y,x=task.run([v.path for v in q])
    require(all(np.array_equal(v.result,val) for v,val in zip(q,y,strict=True)),'replay failed')
    obs,_=oracle(task,r['width'],[v.path for v in q],y,x)
    observations=obs.astype('<f2').tobytes()
    recs=[material(task,r,z) for z in q]
    charge,b=static(task.rel,lib)
    ref=composition(b,r['width'])
    data=dict(parent=r['digest'],style=options(r),counts=counts,paths=recs,picked=picked,
               ledger=ledger,features=sha(observations),classic=charge,ref=ref)
    return data,base64.b64encode(observations).decode(),rollout


def collect(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net,info=recover(a.policy)
    net.eval()
    b=load(a.book)
    db=db_open(a.out,config(b,sha(a.policy.read_bytes()),a))
    lib=library()
    require(1<=a.active<a.checks<=128 and 1<=a.depth<=4,'bounds')
    stats=Counter()
    for i,r in enumerate(b['parts']['train'][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        key=r['digest'],'train',i
        q=fetch(db,key)
        if not q:
            wall=time.monotonic()
            t=cpu()
            v,buf,steps=visit(r,lib,net,a)
            q=dict(data=v,seal=sha(raw(v)),features=buf,rollout=steps,
                   cpu=cpu()-t,wall=time.monotonic()-wall)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(q),4)))
        data=q['data']
        require(q['seal']==sha(raw(data)) and data['parent']==key[0] and
            sha(base64.b64decode(q['features']))==data['features'],'attempt')
        if a.replay:
            v,_,_=visit(r,lib,net,a)
            require(raw(v)==raw(data),'replayed choices disagree')
        blocks={tuple(z['gates']):z['score'][0] for z in data['paths']}
        route=min(blocks,key=blocks.get)
        best=blocks[route]
        base=blocks[()]
        prior=data['ref'][0]
        stats.update(n=1,labels=len(blocks),active=sum(map(len,data['picked'])),
           trials=sum(v[0] for v in data['counts']),legal=sum(v[1] for v in data['counts']),
           better=int(best<prior),gain=100*(1.-best/prior),
           delayed=int(best<min(base,prior) and any(blocks[route[:j]]>base for j in range(1,len(route)))),
           cpu=q['cpu'],wall=q['wall'],rollout=q['rollout'])
        if stats['n'] in (1,4,16) or stats['n']%64==0:print(i,dict(stats),flush=True)
    print('done',dict(stats),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','policy','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,end=4096,lanes=1,lane=0,active=5,checks=12,depth=4).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--replay',action='store_true')
    collect(p.parse_args())

