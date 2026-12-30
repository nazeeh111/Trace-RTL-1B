"""Fit paired action effects, with optional disjoint-family diagnostics."""
import argparse
from collections import Counter
import gzip
import json
import math
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from domain import checked, corpus, cpu, raw, sha, PARTS
from mapping import signature
from advantages import ARCH,BOUND,Effect,STRUCT,WIDTH
from contrasts import LIMIT

KINDS = ('measured','blind','shuffle','proxy','blind-shuffle','blind-proxy')
EDGES = np.triu_indices(LIMIT,k=1)


def stamp():
    return signature(('contrasts.py','advantages.py','fit_pairs.py'))


class Ledger:
    def __init__(self,path,partial):
        source = gzip.decompress(path.read_bytes())
        self.key = sha(source)
        contents = json.loads(source)
        examples,_ = corpus('fit')
        examples.sort(key=lambda e:(e.index,e.family))
        self.origins = len(contents['records'])
        checked(partial or self.origins==len(examples),'incomplete fitting ledger')
        checked(self.origins<=len(examples),'extra origins')
        groups = []
        errors = 0
        for e,item in zip(examples[:self.origins],contents['records'],strict=True):
            checked(item['origin']==e.identity,'counterfactual origin mismatch')
            for p in item['points']:
                opts = p['options']
                checked(2<=len(opts)<=LIMIT and item['baseline']==opts[0]['aig'],
                        'unmatched state')
                labels = [item['labels'][j['aig']] for j in opts]
                if not all(v['metrics'].get('cec') and v['metrics'].get('slack',-1.)>=0
                           for v in labels):
                    errors += 1
                    continue
                groups.append((e.family,opts,labels,p['scale']))
        self.lost = errors
        count = len(groups)
        self.family = []
        self.observed = np.zeros((count,LIMIT),bool)
        self.x = np.zeros((count,LIMIT,WIDTH),np.float32)
        self.raw_price = np.zeros((count,LIMIT))
        self.removable = np.zeros((count,LIMIT))
        self.y = np.zeros((count,LIMIT))
        self.nodes = np.zeros((count,LIMIT))
        self.proxy = np.zeros((count,LIMIT))
        self.scales = np.empty((count,1))
        for i,(family,opts,labels,scale) in enumerate(groups):
            self.family.append(family)
            self.scales[i,0] = scale
            for j,(a,v) in enumerate(zip(opts,labels,strict=True)):
                self.x[i,j] = a['features']
                self.raw_price[i,j] = a['fee']
                self.removable[i,j] = a['joint']
                self.y[i,j] = v['metrics']['area']
                self.proxy[i,j] = v['virtual']
                self.nodes[i,j] = v['score'][0]
                self.observed[i,j] = True
        self.family = np.asarray(self.family)
        self.states = count
        self.pairs = self.observed[:,EDGES[1]]
        self.gaps = (self.raw_price-self.raw_price[:,:1])/self.scales
        checked(np.all(np.isfinite(self.x)) and np.all(self.scales>0),'invalid observations')

    def targets(self,kind,seed):
        if 'proxy' in kind:
            values = self.proxy
        else:
            values = self.y.copy()
            if 'shuffle' in kind:
                gen = np.random.default_rng(seed+77917)
                for i,n in enumerate(self.observed.sum(axis=1)):
                    gen.shuffle(values[i,:n])
        return values/(.84*self.scales)

    def normalizer(self,ids,kind):
        x = self.x[ids][self.observed[ids]].astype(np.float64)
        scale = 1./np.maximum(.10,x.std(axis=0))
        if kind.startswith('blind'):
            scale[STRUCT:] = 0.
        return np.stack([x.mean(axis=0),scale]).astype(np.float32)


def network():
    model = nn.Sequential(nn.Linear(WIDTH,24),nn.ReLU(),nn.Linear(24,12),nn.ReLU(),
                          nn.Linear(12,1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def fit(data,kind,seed,epochs,training):
    start = cpu()
    torch.manual_seed(seed)
    norm = data.normalizer(training,kind)
    x = torch.from_numpy((data.x-norm[0])*norm[1])
    target = torch.from_numpy(data.targets(kind,seed).astype(np.float32))
    prior = torch.from_numpy(data.gaps.astype(np.float32))
    pairs = torch.from_numpy(data.pairs.astype(np.float32))
    active = torch.from_numpy(data.observed.astype(np.float32))
    i,j = map(torch.from_numpy,EDGES)
    net = network()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.025,foreach=False)
    history = []
    for epoch in range(epochs):
        rate = .00020+.0028*(.5+.5*math.cos(math.pi*epoch/epochs))
        optimizer.param_groups[0]['lr'] = rate
        gen = np.random.default_rng(812713*seed+epoch)
        seq = torch.from_numpy(gen.permutation(training))
        totals = np.zeros(4)
        steps = 0
        for b in seq.split(96):
            optimizer.zero_grad(set_to_none=True)
            adjust = net(x[b]).squeeze(-1).clamp(-BOUND,BOUND)
            price = adjust+prior[b]
            delta = price[:,i]-price[:,j]
            truth = (target[b][:,i]-target[b][:,j]).clamp(-4.,4.)
            regular = (adjust.square()*active[b]).sum()/active[b].sum()
            weight = pairs[b]/pairs[b].sum()
            effect = (F.smooth_l1_loss(delta,truth,reduction='none',beta=.5)*weight).sum()
            decisive = torch.clamp(truth.abs(),max=1.)*weight
            ranking = (F.softplus(-1.5*torch.sign(truth)*delta)*decisive).sum()
            objective = effect+.28*ranking+.045*regular
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(),4.)
            optimizer.step()
            totals += [float(z.detach()) for z in (objective,effect,ranking,regular)]
            steps += 1
        checked(np.isfinite(totals).all(),'nonfinite fit')
        history.append(dict(epoch=epoch+1,lr=rate,losses=(totals/steps).tolist()))
    with torch.no_grad():
        scores = net(x).squeeze(-1).clamp(-BOUND,BOUND).numpy()
    return net,norm,scores,history,cpu()-start


def export(dest,data,kind,seed,epochs):
    ids = np.arange(data.states)
    net,norm,out,history,cost = fit(data,kind,seed,epochs,ids)
    header = dict(fit=kind,seed=seed,epochs=epochs,architecture=ARCH,source=data.key,
                  implementation=stamp(),parents=data.origins,states=len(ids),failed=data.lost,
                  pairs=int(data.pairs.sum()),actions=int(data.observed.sum()))
    archive = dict(header=np.frombuffer(raw(header),np.uint8),normal=norm)
    for i,layer in enumerate(net[::2]):
        archive[f'w{i}'] = layer.weight.detach().numpy().T.copy()
        archive[f'b{i}'] = layer.bias.detach().numpy().copy()
    folder = dest/f'pair-{kind}-{seed}'
    folder.mkdir(exist_ok=True,parents=True)
    temporary = folder/'partial.npz'
    np.savez(temporary,**archive)
    reader = Effect(temporary)
    flat = data.x.reshape(-1,WIDTH)
    expected = reader(flat).reshape(out.shape)
    checked(np.allclose(out,expected,atol=1e-5,rtol=1e-5),'effect export changed')
    os.replace(temporary,folder/'price.npz')
    (folder/'training.json').write_bytes(raw(dict(cpu=cost,training=history)))
    print('fit',kind,seed,reader.key,round(cost,3),history[-1]['losses'],flush=True)


def stats(d,price,mask):
    chosen = np.where(d.observed,price,np.inf).argmin(1)
    oracle = np.where(d.observed,d.y,np.inf).min(1)
    retained = d.y[np.arange(d.states),chosen]
    delta = (d.y[:,0]-retained)[mask]
    a,b = EDGES
    diff = price[:,a]-price[:,b]
    gold = d.y[:,a]-d.y[:,b]
    eligible = d.pairs & mask[:,None] & (gold!=0)
    correct = (np.sign(diff)==np.sign(gold))&eligible
    half = ((diff==0)&eligible).sum()*.5
    return dict(states=len(delta),wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                changed=int((chosen[mask]!=0).sum()),mean_area_saved=float(delta.mean()),
                mean_regret=float((retained-oracle)[mask].mean()),
                decisive=int(eligible.sum()),accuracy=float((correct.sum()+half)/max(1,eligible.sum())))


def diagnostic(data,args):
    """Both training and scoring use only fitting parents. Group by generator."""
    assignment = {f:i%5 for i,f in enumerate(PARTS['fit'])}
    folds = np.array([assignment[f] for f in data.family])
    controls = dict(hand=data.raw_price,joint=data.raw_price-.8*data.removable,
                    oracle=data.y)
    costs = {}
    checkpoints = args.out/'folds'
    checkpoints.mkdir(exist_ok=True,parents=True)
    for kind in args.kinds:
        prices = np.zeros_like(data.raw_price)
        cost = 0.
        for k in range(5):
            train = np.flatnonzero(folds!=k)
            audit = np.flatnonzero(folds==k)
            key = sha(raw([data.key,kind,k,args.seed,args.epochs,stamp()]))
            file = checkpoints/(key+'.json')
            if file.is_file():
                q = json.loads(file.read_bytes())
            else:
                net,norm,adj,hist,elapsed = fit(data,kind,args.seed,args.epochs,train)
                q = dict(values=adj[audit].tolist(),fit_cpu=elapsed)
                tmp = file.with_suffix('.tmp')
                tmp.write_bytes(raw(q))
                tmp.replace(file)
            prices[audit] = data.raw_price[audit]+data.scales[audit]*np.asarray(q['values'])
            cost += q['fit_cpu']
            print('fold',kind,k,len(train),len(audit),round(cost,3),flush=True)
        controls[kind] = prices
        costs[kind] = cost
    panels = {}
    for family in ['all',*PARTS['fit']]:
        mask = np.ones(data.states,dtype=bool) if family=='all' else data.family==family
        if not mask.any():
            continue
        panels[family] = {k:stats(data,v,mask) for k,v in controls.items()}
    evidence = dict(ledger=data.key,program=stamp(),epochs=args.epochs,seed=args.seed,
                    assignment=assignment,panels=panels,fit_cpu=costs)
    (args.out/'diagnostics.json').write_text(json.dumps(evidence,indent=2,sort_keys=True)+'\n')
    for name,report in panels['all'].items():
        print(name,report,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('ledger',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=6311)
    p.add_argument('--epochs',type=int,default=36)
    p.add_argument('--kinds',nargs='+',choices=KINDS,default=['measured','blind','shuffle','proxy'])
    p.add_argument('--diagnostic',action='store_true')
    p.add_argument('--pilot',action='store_true')
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ledger = Ledger(a.ledger,a.pilot)
    print(ledger.key,ledger.states,ledger.origins,ledger.lost,flush=True)
    if a.diagnostic:
        diagnostic(ledger,a)
    else:
        for name in a.kinds:
            export(a.out,ledger,name,a.seed,a.epochs)
