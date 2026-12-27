"""Compare actual gate unions to the native decoder on development relations."""
from supply import (stream,cones,base,ratio,raw,np,construct,require,Counter,code,time,Path,torch)
from machines import load,reconstruct
from programs import equivalent,represent
from predictor import restore
from coordinates import prices
from oracle import sample,random
import argparse


def check(a):
    torch.set_num_threads(1)
    models={}
    for f in a.model:
        name,v=f.split('=',1)
        models[name]=restore(Path(v))[0]
    data=load(a.book)
    totals={}
    tick=time.process_time()
    hits=0
    rng=random.Random(832)
    for j,row in enumerate(data['parts']['selection'][:a.end]):
        c=reconstruct(row)
        if j<12:
            for t in c.stages:
                left=sample(t.count,rng,12)
                right=sample(t.following,rng,24)
                matrix=prices(t,left,right)[0]
                for m,code in enumerate(left):
                    details=cones(t,code)
                    for n,q in enumerate(right):
                        require(details.charge(q)==matrix[m,n],'charge')
                        hits+=1
        features=represent(c)
        pool=[]
        for alpha in a.alpha:
            plans=[('ratio','ratio',None,1.)]
            for w in a.weights:
                plans.append(('analytic'+str(w),'analytic',None,w))
                for key,v in models.items():
                    plans.append((key+str(w),'tail' if key.startswith('tail') else 'logits',v,w))
            for name,method,net,w in plans:
                g,out=stream(c,method,net,w,alpha,a.fee,a.extra,features)
                pool.append(g)
                r=out['result']
                totals.setdefault((name,alpha),Counter()).update(n=1,units=r['units'],aig=r['aig'],
                             depth=r['depth'],cpu=out['cpu'])
        equivalent(c,pool)
        if j in (0,7,31,99,199) or j+1==a.end:
            print('selection',j+1,'cpu',round(time.process_time()-tick,3),'verified',hits)
            print(' '.join('%s/%s=%d/%d'%(k[0],k[1],v['units'],v['aig']) for k,v in
                        sorted(totals.items(),key=lambda x:x[1]['units'])))
    for k,r in totals.items():print(k,dict(r))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('--model',nargs='*',default=[])
    p.add_argument('--end',type=int,default=64)
    p.add_argument('--alpha',nargs='+',type=float,default=[.72])
    p.add_argument('--weights',nargs='+',type=float,default=[1.])
    p.add_argument('--extra',type=int,default=0)
    p.add_argument('--fee',type=float,default=1.)
    check(p.parse_args())
