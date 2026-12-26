"""Intervene on one action of a frozen steering policy before synthesis.

For each prefix, compare the policy move with a rival chosen from its
own actions by minimizing the cell estimate of a binary completion. If
that picks the same move, use the best distinct move. Save both the
temporary circuit (binary continuation) and the final circuit (neural
continuation) on each branch. Neither completion sees any tool output.
"""
from routing import Path,FORGE,sha,raw,uniform,check,actions,verify,emit
from factors import expand,signature,np
from tablegen import restore,read
from collect_bus import cpu,open_db,fetch,dump,execute,cfg
import time
import argparse


def revision():
    return sha(Path(__file__).read_bytes()+signature().encode()+(FORGE/'order/map_cost.py').read_bytes())


def charge(rows,plan):
    price=0
    for a in plan:
        q=expand(rows,(a,))
        price+=float(q.x[0,0])
        rows=q.children[0]
    check(len(rows)==1,'incomplete continuation')
    return price


def binary(k,a):return (a,)+uniform(k-a[0].bit_count())


def estimates(opts,k):
    # The two continuations of a forced action share the action's cost.
    return [float(x[0])+charge(child,uniform(k-a[0].bit_count()))
            for a,x,child in zip(opts.moves,opts.x,opts.children,strict=True)]


def complete(net,d):
    from chooser import decide
    result=[]
    while len(d)>1:
        opts,z,_=decide(net,d,True)
        i=int(np.argmax(z))
        result.append(opts.moves[i])
        d=opts.children[i]
    return tuple(result)


def trial(t,net,seed):
    from chooser import decide
    path=complete(net,t.data)
    prefix=()
    d=t.data
    # Most interventions are at the root. Sample a later decision on
    # one third of the trajectories with a nontrivial suffix.
    n=0
    if seed%3==2:
        for a in path[:-1]:
            if d.shape[0]>>(a[0].bit_count())<4:break
            d=expand(d,(a,)).children[0]
            n+=1
        if n:n=1+seed//3%n
    d=t.data
    prefix=path[:n]
    for a in prefix:d=expand(d,(a,)).children[0]
    k=len(d).bit_length()-1
    opts,p,_=decide(net,d,True)
    i=int(np.argmax(p))
    scores=estimates(opts,k)
    check(k>=2 and opts.moves[i]==path[n],'intervention')
    ranking=sorted(range(len(scores)),key=lambda j:(scores[j],-p[j],j))
    # A tie with the myopic action must still yield a different proposal.
    j=next(j for j in ranking if j!=i)
    plans={}
    for name,u in [('actor',i),('rival',j)]:
        a=opts.moves[u]
        plans[name+'0']=prefix+binary(k,a)
        plans[name+'1']=prefix+(a,)+complete(net,opts.children[u])
    check(plans['actor1']==path,'rollout drift')
    context=dict(prefix=prefix,ids=[i,j],ranks=[ranking.index(x) for x in (i,j)],
                 moves=[opts.moves[x] for x in (i,j)],logits=[p[x] for x in (i,j)],
                 estimates=[scores[x] for x in (i,j)],actions=len(opts.moves),k=k)
    return plans,context


def settings(book,actor):
    return dict(base=cfg(book),actor=sha(actor.read_bytes()),code=revision(),
                policy=sha(Path(__file__).with_name('chooser.py').read_bytes()))


def collect(a):
    from chooser import restore as policy,torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net,info=policy(a.actor)
    book=read(a.book)
    db=open_db(a.db,settings(book,a.actor))
    start=cpu()
    begin=time.monotonic()
    used=0
    check(0<=a.lane<a.lanes and a.limit>0,'range')
    for j,r in enumerate(book['parts'][a.part][:a.limit]):
        if j%a.lanes!=a.lane or fetch(db,r) is not None:continue
        t=restore(r)
        t0=cpu()
        programs,event=trial(t,net,int(r['hash'][:12],16))
        planning=cpu()-t0
        result=execute(t,programs)
        result.update(record=r,context=event,planning=planning)
        with db:db.execute('insert into trials values (?,?,?,?)',(r['hash'],a.part,j,dump(result)))
        used+=1
        if used<=5 or used%10==0:
            print(a.part,j,used,r['family'],event['k'],event['ids'],[v['mapped'][0] for v in result['impl'].values()],
                  round(cpu()-start,3),round(time.monotonic()-begin,2),flush=True)
    print('finished',used,round(cpu()-start,3),round(time.monotonic()-begin,3))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','db','actor'):p.add_argument(k,type=Path)
    p.add_argument('--part',choices=['train','selection'],default='train')
    for k,v in dict(limit=1<<20,lanes=1,lane=0).items():p.add_argument('--'+k,type=int,default=v)
    return p


if __name__=='__main__':collect(parser().parse_args())
