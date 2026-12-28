"""Fit a small additive non-neural model from exactly the same traces.

The independent variables are the local features, number of blocks and
internal summaries, mode counts, depth, sum of log lengths and fanout.
Charge is accumulated additively. To optimize for area under a delay
limit, solve the same interval problem with a uniform learned delay
per level and a context-dependent intercept. Raw measurements always
decide what actually met timing.
"""
from synthesize import (Path,np,raw,require,sha,cpu,json,features,load,db_open,
               argparse,random,assign,restore,zlib,unpack,solve,best,
               programmed,code as decoder)
from chunks import config,stats
from audit import write
import math


def code():return sha(Path(__file__).read_bytes()+decoder().encode())


def descriptors(x,actions):
    n=sum(u[0] for u in actions)
    size=sum(w-1 for w,k in actions)
    depth=stats(actions)['depth']
    return np.array([1.,*x,size/12.,sum(math.log2(w) for w,k in actions)/12.,
                 sum(w for w,k in actions if k&1)/20.,
                 sum(w-1 for w,k in actions if k&2)/12.,depth/20.])


def rows(b,d,n):
    for i,r in enumerate(b['parts']['train'][:n]):
        hit=d.execute('select item from attempts where parent=? and fold=? and idx=?',
                       (r['digest'],'train',i)).fetchone()
        require(hit,'missing intervention')
        q=json.loads(zlib.decompress(hit[0]))
        require(q['parent']==r['digest'] and q['seal']==sha(raw(q['arms'])),'plan')
        t=q['local']
        x=features(r['width'],assign(restore(r),t['bits']),unpack(t['expr']))
        data=[]
        for k,v in q['arms'].items():
            actions=v['plan']['actions']
            if not actions:continue
            z=q['metrics'][v['graph']]
            if 'error' in z:break
            data.append((descriptors(x,actions),[z['area'],2.-z['slack']]))
        else:yield sha(raw([q['parent'],q['seal'],q['metrics']])),data


def fit(b,d,n,regularization):
    stamp=[]
    chis=[]
    ys=[]
    for digest,points in rows(b,d,n):
        stamp.append(digest)
        x,y=map(np.array,zip(*points,strict=True))
        # Counterfactual differences get extra weight by using the
        # same-design mean response as a control variate.
        chis.extend((x,(x-x.mean(0))*2.))
        ys.extend((y,(y-y.mean(0))*2.))
    require(len(stamp)>=n*.9,'low coverage')
    xb,yb=map(np.vstack,(chis,ys))
    penalty=np.eye(xb.shape[1])*regularization
    penalty[0,0]=0.
    beta=np.linalg.solve(xb.T@xb+penalty,xb.T@yb)
    residual=yb-xb@beta
    rms=np.sqrt((residual**2).mean(0)).tolist()
    return dict(engine=code(),samples=len(stamp),train=n,sha=sha(raw(stamp)),reg=regularization,
                weights=beta.tolist(),rms=rms)


def optimize(x,width,data,deadline,limit=6):
    b=np.array(data['weights'])
    base=np.r_[1.,x]@b[:-5]
    dx=b[-5:].copy()
    dx/=np.array([[12.],[12.],[20.],[12.],[20.]])
    rate=max(dx[-1,1],.008)
    # Fit a fixed fanout penalty and incremental times on the same
    # traffic statistics. Consider two independent DP objectives,
    # using signed residuals only to re-evaluate their legal fronts.
    # Estimated area may decrease with level so its weight enters
    # the ranking after each individual structural decode.
    values=[]
    states=0
    for complexity in [False,True]:
        a0=max(base[1],0.)
        info=[a0,a0,0.,0.,0.,base[0],0.,0.,0.]
        ops=[]
        for j in range(4):
            c,e=dx[0]+(dx[3] if j&2 else 0.)
            p,q=dx[2] if j&1 else (0.,0.)
            step=max(rate+(q if complexity else 0.),.004)
            join=max(p+2.5,.2) if complexity else 2.5
            inner=max(c,.18) if complexity else 1.65
            ops.append([step,max(dx[1,1],0.) if complexity else 0.,
                        rate,max(rate+e,.004) if complexity else rate,0.,inner,join])
        front,count=solve(width,False,info,ops,max_width=limit)
        states+=count
        for row in front:
            f=descriptors(x,row.actions)@b
            values.append(type(row)(float(f[0]),float(f[1]),row.actions))
    choice=best(values,deadline)
    return programmed(choice.actions),dict(states=states,frontier=len(values),area=choice.cost,
                   delay=choice.arrival,deadline=deadline,feasible=choice.arrival<=deadline)


def run(a):
    d=db_open(a.data)
    b=load(a.book)
    conf=json.loads(d.execute('select config from header where idx=0').fetchone()[0])
    require(conf==config(b,conf['samples']),'different training traces')
    t=cpu()
    report=fit(b,d,a.train,a.reg)
    print('rms',report['rms'],'slopes',report['weights'][-5:],flush=True)
    check=0
    for i,r in enumerate(b['parts']['selection'][:a.valid]):
        row=d.execute('select item from attempts where idx=? and fold=?',(i,'selection')).fetchone()
        q=json.loads(zlib.decompress(row[0]))
        v=q['local']
        x=features(r['width'],assign(restore(r),v['bits']),unpack(v['expr']))
        proposal,reason=optimize(x,r['width'],report,1.80)
        check+=int(reason['feasible'])
    print('checks',check,a.valid,report['sha'])
    write(a.out,dict(report,cpu=cpu()-t))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','data','out'):p.add_argument(k,type=Path)
    p.add_argument('--train',type=int,default=256)
    p.add_argument('--valid',type=int,default=80)
    p.add_argument('--reg',type=float,default=.4)
    run(p.parse_args())
