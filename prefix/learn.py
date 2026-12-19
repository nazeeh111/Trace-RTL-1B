"""Predict implementation costs of a prefix graph from measured training examples."""
from add import *
import numpy as np

def features(n,p):
    # One carry node at each bit. Skip length two often collapses in mapping,
    # so calculate path statistics under both structural hypotheses.
    nodes=set()
    def blocks(i,d):
        if d<=1 or (i,d) in nodes:return
        nodes.add((i,d))
        blocks(i,d//2)
        blocks(i-d//2,d-d//2)
    for i,d in enumerate(p[:-1]):blocks(i,d)
    f=[1/n,n,len(nodes)/n]
    for a,b in [(2,2),(3,4),(5,8),(9,n)]:
        f.append(sum(a<=d<=b for d in p[:-1])/n)
    for threshold in [1,2]:
        depth=[0]
        fan=[0]*n
        savings=0
        for i,d in enumerate(p[:-1]):
            if d<=threshold:d=1
            j=i+1-d
            fan[j]+=1
            depth.append(1+max(depth[j],math.ceil(math.log2(d))))
            savings+=d-1
        f.extend([max(depth),sum(depth)/n,max(fan),sum(x>1 for x in fan)/n,savings/n])
    return f

def fit():
    rows=[json.loads(l) for l in Path('train.jsonl').read_text().splitlines()]
    expected={hashlib.sha256(construct(n,o,p).encode()).hexdigest() for n,o,k,p in labels()}
    assert len(rows)==len(expected) and set(r['sha'] for r in rows)==expected
    assert all(r['op']=='add' and r['n'] in TRAIN and r['sat'] and
               hashlib.sha256(construct(r['n'],r['op'],r['p']).encode()).hexdigest()==r['sha'] for r in rows)
    x=np.array([features(r['n'],r['p']) for r in rows])
    y=np.array([[r['area']/r['n'],r['slack_ns']] for r in rows])
    a=x.mean(0);b=x.std(0)+1e-8;c=y.mean(0);d=y.std(0)
    z=(x-a)/b;t=(y-c)/d
    weights=dict(a=a,b=b,c=c,d=d)
    zz=np.c_[z,np.ones(len(z))]
    weights['linear']=np.linalg.solve(zz.T@zz+np.eye(zz.shape[1])*2,zz.T@t)
    for seed in range(5):
        g=np.random.default_rng(seed)
        w=[g.normal(size=(z.shape[1],24))*.15,np.zeros(24),g.normal(size=(24,2))*.15,np.zeros(2)]
        m=[0]*4;v=[0]*4
        for step in range(1,501):
            h=np.tanh(z@w[0]+w[1])
            err=(h@w[2]+w[3]-t)/len(t)
            back=err@w[2].T*(1-h*h)
            for j,grad in enumerate([z.T@back,back.sum(0),h.T@err,err.sum(0)]):
                grad+=.004*w[j]
                m[j]=.9*m[j]+.1*grad
                v[j]=.999*v[j]+.001*grad**2
                w[j]-=.01*m[j]/(1-.9**step)/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        for j,r in enumerate(w):weights[f's{seed}_{j}']=r
    np.savez('prefix.npz',**weights)

def candidates(n):
    rng=random.Random(418+n)
    plans=[plan(n,k) for k in ['ripple','skip2','skip4','skip8','bk','ks']]
    for b in [3,4,5,6,8]:
        for start in range(b,n-1,b):
            for end in range(start+1,n,b):
                p=plan(n,'ripple')
                for i in range(start,end,b):p[i]=b
                plans.append(p)
    plans.extend(rng_plan(n,rng) for _ in range(768))
    return [list(p) for p in dict.fromkeys(tuple(p[:-1]+[1]) for p in plans)]

def choose(n,op,model,audit=False):
    assert n not in TRAIN
    plans=candidates(n)
    x=np.array([features(n,p) for p in plans])
    z=(x-model['a'])/model['b']
    pred=[]
    for seed in range(5):
        w,b,u,v=[model[f's{seed}_{j}'] for j in range(4)]
        pred.append((np.tanh(z@w+b)@u+v)*model['d']+model['c'])
    linear=np.c_[z,np.ones(len(z))]@model['linear']*model['d']+model['c']
    mean=np.mean(pred,0)
    sd=np.std(pred,0)
    def select(cost):
        area,slack=cost.T
        floor=.12 if op=='add' else .25
        return plans[np.argmin(area+10*np.maximum(0,floor-slack))]
    if audit:
        return {'skip3':plan(n,'skip3'), **{f'seed{i}':select(v) for i,v in enumerate(pred)}}
    # Rough gate-count / depth heuristic with a conservative carry-depth cap.
    cap=43 if op=='add' else 39
    heuristic=plans[np.argmin(x[:,2]+10*np.maximum(0,x[:,12]-cap))]
    return {'depth':heuristic,'neural':select(mean+sd*[.5,-.5]),'linear':select(linear),'random':random.Random(207+n).choice(plans)}

TEST=[(n,'add') for n in [16,24,32,40,48,56,64,72]]+[(32,'sub'),(64,'sub'),(32,'cin'),(64,'cin'),(32,'addsub'),(64,'addsub')]
def jobs():
    model=dict(np.load('prefix.npz'))
    for n,op in TEST:
        yield n,op,'default',None
        for k,p in choose(n,op,model).items():yield n,op,k,p
        for k in ['ripple','skip2','skip4','skip8','ks','brent']:
            if k=='brent':
                p=[0]+[min((i+1)&-(i+1),(i+1)//2) for i in range(1,n)]
            else:p=plan(n,k)
            yield n,op,k,p
if __name__=='__main__':
    if 'fit' in sys.argv:fit()
    if 'test' in sys.argv:
        frozen=list(jobs())
        Path('frozen.json').write_text(json.dumps(dict(weights=hashlib.sha256(Path('prefix.npz').read_bytes()).hexdigest(),jobs=frozen)))
        batch(frozen,'test')
