from evaluate import *

def baseline(data):
    x=data[:,1:];y=np.log(data[:,0])
    mu=x.mean(0);sd=x.std(0)+1e-6
    z=(x-mu)/sd
    # Sibling-centered scores remove any common intercept.
    coeff=np.linalg.solve(z.T@z+np.eye(z.shape[1]),z.T@y)
    return mu,sd,coeff

if __name__=='__main__':
    data=np.load('dag-dataset.npz')['x']
    np.savez('linear.npz',*baseline(data))
    models={'ridge':baseline(data)}
    for seed in (11,23,37):
        copied=data.copy()
        np.random.default_rng(seed).shuffle(copied[:,0])
        models['shuffled'+str(seed)]=baseline(copied)
    rows=[]
    for n in [6,7,8]:
        t=Truth(n)
        for name,y in fresh(n):
            rows.append(dict(n=n,name=name,**{k:direct(t,y,m)[0] for k,m in models.items()}))
    for k in models:print(k,sum(r[k]['aig'] for r in rows),sum(r[k]['expanded'] for r in rows))
    Path('control.json').write_text(json.dumps(rows,indent=2))
