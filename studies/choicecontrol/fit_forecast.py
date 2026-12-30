"""Predict the signed residual of the provisional cut cover from actual maps."""
from argparse import ArgumentParser
from pathlib import Path
import json
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from domain import PARTS,corpus,raw,sha,cpu,checked
from mapping import database,configured,unpack,signature
from proposal_archive import version
from provisional import WIDTH,NOMINAL,ARCH,Forecast

MODES = ('measured','blind','shuffle','blind-shuffle')


class Set:
    def __init__(self,path):
        source = database(path)
        checked(configured(source)['program']==version(),'rebuild features')
        examples,_ = corpus('fit')
        examples.sort(key=lambda e:(e.index,e.family))
        self.n = len(examples)
        self.seen = np.zeros((self.n,12),bool)
        self.price = np.zeros((self.n,12),np.float32)
        self.count = np.zeros((self.n,12),np.float32)
        self.area = np.zeros((self.n,12),np.float32)
        self.x = np.zeros((self.n,12,WIDTH),np.float32)
        self.family = np.array([e.family for e in examples])
        stamps = []
        for i,z in source.execute('select idx,item from blocks order by idx'):
            r = unpack(z)
            checked(r['origin']==examples[i].identity and len(stamps)==i,'wrong table')
            stamps.append(sha(raw(r)))
            for j,(x,t,c,y) in enumerate(r['samples']):
                self.seen[i,j] = True
                self.price[i,j] = t
                self.count[i,j] = c
                self.area[i,j] = y
                self.x[i,j] = x
        source.close()
        checked(len(stamps)==self.n and self.seen[:,0].all(),'missing origin')
        self.digest = sha(raw(stamps))


def target(d,kind,seed):
    values = d.area.copy()
    if 'shuffle' in kind:
        rng = np.random.default_rng(seed+84903)
        for t,n in zip(values,d.seen.sum(axis=1),strict=True):
            rng.shuffle(t[:n])
    return values


def normal(d,kind,ids):
    x = d.x[ids][d.seen[ids]].astype(np.float64)
    scale = 1./np.maximum(.04,x.std(axis=0))
    if kind.startswith('blind'):
        scale[NOMINAL:] = 0.
    return np.stack([x.mean(0),scale]).astype(np.float32)


def fit(d,kind,seed,epochs,ids):
    t = cpu()
    torch.manual_seed(seed)
    norm = normal(d,kind,ids)
    x = torch.from_numpy((d.x-norm[0])*norm[1])
    active = torch.from_numpy(d.seen.astype(np.float32))
    y = torch.from_numpy(target(d,kind,seed))
    base = torch.from_numpy(d.price)
    count = torch.from_numpy(d.count)
    sizes = torch.clamp(active.sum(1,keepdim=True),min=1.)
    scales = torch.clamp(y.sum(1,keepdim=True)/sizes,min=1.).sqrt()
    model = nn.Sequential(nn.Linear(WIDTH,24),nn.ReLU(),nn.Linear(24,12),nn.ReLU(),nn.Linear(12,1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.02,foreach=False)
    history = []
    for epoch in range(epochs):
        lr = .0002+.0027*(.5+.5*math.cos(math.pi*epoch/epochs))
        optimizer.param_groups[0]['lr'] = lr
        order = torch.from_numpy(np.random.default_rng(7110*seed+epoch).permutation(ids))
        accum = np.zeros(3)
        steps = 0
        for b in order.split(40):
            optimizer.zero_grad(set_to_none=True)
            r = model(x[b]).squeeze(-1).clamp(-.8,.8)
            e = (base[b]+count[b]*r-y[b])/scales[b]
            centered = e-(e*active[b]).sum(1,keepdim=True)/sizes[b]
            def l1(q):
                return (active[b]*F.smooth_l1_loss(q,torch.zeros_like(q),beta=.3,
                                                   reduction='none')).sum()/active[b].sum()
            absolute,relative = l1(e),l1(centered)
            objective = absolute+5.*relative+.03*(r.square()*active[b]).mean()
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
            accum += [float(z.detach()) for z in [objective,absolute,relative]]
            steps += 1
        checked(np.isfinite(accum).all(),'invalid objective')
        history.append(dict(epoch=epoch+1,lr=lr,losses=(accum/steps).tolist()))
    with torch.no_grad():
        pred = model(x).squeeze(-1).clamp(-.8,.8).numpy()
    return model,norm,pred,history,cpu()-t


def linear(d,ids):
    norm = normal(d,'measured',ids)
    x = ((d.x-norm[0])*norm[1]).astype(np.float64)
    u = np.concatenate([np.ones((*x.shape[:2],1)),x],axis=2)
    mean = d.area.sum(axis=1,keepdims=True)/d.seen.sum(axis=1,keepdims=True)
    x = np.concatenate([u*d.count[:,:,None],(d.area-d.price)[:,:,None]],axis=2)
    z = x[ids]/np.sqrt(mean[ids])[:,:,None]
    seen = d.seen[ids]
    relative = z-z.sum(axis=1,keepdims=True)/seen.sum(axis=1)[:,None,None]
    design = np.concatenate([z[seen],math.sqrt(5.)*relative[seen]])
    a,b = design[:,:-1],design[:,-1]
    beta = np.linalg.solve(a.T@a+150.*np.eye(a.shape[1]),a.T@b)
    return d.price+d.count*(u@beta)


def summarize(d,price,keep):
    seen = d.seen[keep]
    y = d.area[keep]
    t = np.where(seen,price[keep],np.inf)
    y2 = np.where(seen,y,np.inf)
    order = t.argsort(axis=1,kind='stable')
    ranked = np.take_along_axis(y2,order,axis=1)
    minimum = y2.min(axis=1)
    means = d.area[keep].sum(axis=1)/seen.sum(1)
    i,j = np.triu_indices(12,1)
    valid = seen[:,j]&(y[:,i]!=y[:,j])
    same = (t[:,i]==t[:,j])&valid
    hits = ((y[:,i]<y[:,j])==(t[:,i]<t[:,j]))&valid&~same
    return dict(origins=len(ranked),first=float(np.mean(ranked[:,0]-minimum)),
                three=float(np.mean(ranked[:,:3].min(axis=1)-minimum)),
                first_relative=float(100.*np.mean((ranked[:,0]-minimum)/means)),
                top=int((ranked[:,0]==minimum).sum()),
                accuracy=float((hits.sum()+.5*same.sum())/valid.sum()),pairs=int(valid.sum()))


def export(d,kind,a):
    net,norm,prices,history,cost = fit(d,kind,a.seed,a.epochs,np.arange(d.n))
    stamp = dict(source=d.digest,archive=version(),fit=signature(('fit_forecast.py',)),
                 parents=d.n,examples=int(d.seen.sum()),mode=kind,seed=a.seed,epochs=a.epochs,
                 architecture=ARCH)
    meta = dict(header=np.frombuffer(raw(stamp),np.uint8),normal=norm)
    for j,layer in enumerate(net[::2]):
        meta[f'w{j}'] = layer.weight.detach().numpy().T.copy()
        meta[f'b{j}'] = layer.bias.detach().numpy().copy()
    out = a.destination/f'forecast-{kind}-{a.seed}'
    out.mkdir(exist_ok=True,parents=True)
    np.savez(out/'price.npz',**meta)
    reader = Forecast(out/'price.npz')
    expected = reader(d.x.reshape(-1,WIDTH)).reshape(prices.shape)
    checked(np.allclose(prices,expected,atol=1.e-5,rtol=1.e-5),'export changed')
    (out/'training.json').write_bytes(raw(dict(cpu=cost,training=history)))
    print('fit',kind,reader.key,round(cost,3),history[-1],flush=True)


def diagnose(d,a):
    folds = np.array([PARTS['fit'].index(name)%5 for name in d.family])
    preds = dict(virtual=d.price,size=d.count,blend=.55*d.price+.45*d.count,
                 linear=np.zeros_like(d.price))
    stats = {}
    for k in range(5):
        train = np.flatnonzero(folds!=k)
        ids = np.flatnonzero(folds==k)
        preds['linear'][ids] = linear(d,train)[ids]
    for kind in a.kinds:
        result = np.zeros_like(d.price)
        cpu_total = 0.
        for k in range(5):
            train = np.flatnonzero(folds!=k)
            audit = np.flatnonzero(folds==k)
            _,_,res,_,cost = fit(d,kind,a.seed,a.epochs,train)
            result[audit] = d.price[audit]+d.count[audit]*res[audit]
            cpu_total += cost
            print(kind,k,round(cpu_total,3),flush=True)
        stats[kind] = cpu_total
        preds[kind] = result
    groups = {}
    for f in ('all',*PARTS['fit']):
        mask = np.ones(d.n,bool) if f=='all' else d.family==f
        groups[f] = {name:summarize(d,price,mask) for name,price in preds.items()}
    for name,r in groups['all'].items():
        print(name,r,flush=True)
    a.destination.mkdir(exist_ok=True,parents=True)
    payload = dict(source=d.digest,archive=version(),fit=signature(('fit_forecast.py',)),
                   seed=a.seed,epochs=a.epochs,groups=groups,cpu=stats)
    (a.destination/'forecast-validation.json').write_text(json.dumps(payload,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--seed',type=int,default=6163)
    p.add_argument('--kinds',nargs='+',choices=MODES,default=['measured','blind','shuffle'])
    p.add_argument('--diagnostic',action='store_true')
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    d = Set(a.data)
    print('data',d.digest,d.n,int(d.seen.sum()),flush=True)
    if a.diagnostic:
        diagnose(d,a)
    else:
        for kind in a.kinds:
            export(d,kind,a)
