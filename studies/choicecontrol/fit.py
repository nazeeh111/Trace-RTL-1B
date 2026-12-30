"""Learn local and continuation prices from aggregate ABC area.

All records of an origin remain in the same minibatch. Separate absolute
and within-origin losses reward both calibration and discriminating
alternative programs for the same table.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import numpy as np
import torch
from torch import nn
from archive import dataset, representations
from domain import cpu, raw, sha, checked, COUNT, PARTS
from mapping import signature
from price import Price, ARCH, SIZE, BASE, BIAS, BOUNDS

KINDS = ('measured','blind','permuted','conventional','static',
         'blind-permuted','blind-conventional','blind-static')


def digest(x):
    return sha256(memoryview(x)).hexdigest()


def normal(x,kind):
    sums = np.zeros(SIZE)
    second = np.zeros(SIZE)
    for j in range(0,len(x),8192):
        y = x[j:j+8192,:SIZE].astype(np.float64)
        sums += y.sum(axis=0)
        second += (y*y).sum(axis=0)
    mean = sums/len(x)
    scale = 1./np.sqrt(np.maximum(.01,second/len(x)-mean**2))
    if kind.startswith('blind'):
        scale[BASE:] = 0.
    return np.stack([mean,scale]).astype(np.float32)


def atomic(path,table):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f,**table)
    os.replace(tmp,path)


def network():
    out = []
    for j,(n,m) in enumerate(zip(ARCH,ARCH[1:])):
        layer = nn.Linear(n,m)
        if j==len(ARCH)-2:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        if j:
            out.append(nn.ReLU())
        out.append(layer)
    return nn.Sequential(*out)


def state(net,norm,header):
    result = dict(header=np.frombuffer(raw(header),np.uint8),norm=norm)
    for k,layer in enumerate(net[::2]):
        result[f'w{k}'] = layer.weight.detach().numpy().T.copy()
        result[f'b{k}'] = layer.bias.detach().numpy().copy()
    return result


def refresh(path,net,optim,norm,header,track,epoch):
    payload = state(net,norm,dict(header,epoch=epoch))
    atomic(path/'price.npz',payload)
    payload['track'] = np.frombuffer(raw(track),np.uint8)
    for j,w in enumerate(net.parameters()):
        for k,v in optim.state[w].items():
            payload[f'{j}_{k}'] = v.detach().numpy().copy()
    atomic(path/'restart.npz',payload)
    (path/'training.json').write_text(json.dumps(track,indent=2)+'\n')


def resume(path,net,optim,norm,header):
    if not (path/'restart.npz').is_file():
        return []
    with np.load(path/'restart.npz',allow_pickle=False) as payload:
        track = json.loads(payload['track'].tobytes())
        checked(raw(dict(header,epoch=len(track)))==payload['header'].tobytes() and
                np.array_equal(payload['norm'],norm),'incompatible restart')
        with torch.no_grad():
            for j,layer in enumerate(net[::2]):
                layer.weight.copy_(torch.from_numpy(payload[f'w{j}'].T))
                layer.bias.copy_(torch.from_numpy(payload[f'b{j}']))
            for j,w in enumerate(net.parameters()):
                for k in ('exp_avg','exp_avg_sq','step'):
                    optim.state[w][k] = torch.from_numpy(payload[f'{j}_{k}'])
    return track


def offsets(n):
    return np.concatenate(([0],np.cumsum(n,dtype=np.int64)))


def gather(start,ids):
    return np.concatenate([np.arange(start[j],start[j+1]) for j in ids])


def sum_by(x,groups,k):
    return x.new_zeros(k).index_add_(0,groups,x)


class Examples:
    def __init__(self,sources,limit):
        values,entries,groups = dataset(sources,limit)
        if limit is None:
            checked(len(groups)==COUNT['fit']*len(PARTS['fit']),'incomplete fit')
        self.digest = sha(raw([digest(x) for x in (values,entries,groups)]))
        self.actions = entries[:,0].astype(np.int64)
        self.blocks = offsets(groups)
        self.circuits = offsets(self.actions)
        checked(len(values)==self.circuits[-1],'misaligned data')
        self.rows = torch.from_numpy(values)
        self.value = entries
        self.groups = groups

    def target(self,kind,seed):
        kind = kind.removeprefix('blind-')
        col = {'conventional':3,'static':4}.get(kind,2)
        y = self.value[:,col].copy()
        if kind=='permuted':
            gen = np.random.default_rng(seed+77111)
            for lo,hi in zip(self.blocks,self.blocks[1:]):
                gen.shuffle(y[lo:hi])
        return torch.from_numpy(y)

    def minibatch(self,ids):
        records = gather(self.blocks,ids)
        actions = gather(self.circuits,records)
        size = self.groups[ids]
        groups = torch.from_numpy(np.repeat(np.arange(len(ids)),size))
        owner = torch.from_numpy(np.repeat(np.arange(len(records)),self.actions[records]))
        return (self.rows.index_select(0,torch.from_numpy(actions)),records,owner,groups,
                torch.from_numpy(size).float())


def train(spec,d,kind,seed):
    start = cpu()
    dest = spec.out/f'{kind}-{seed}'
    dest.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    net = network()
    normalizer = normal(d.rows.numpy(),kind)
    norm = torch.from_numpy(normalizer)
    bias = torch.tensor(BIAS)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,foreach=False)
    labels = d.target(kind,seed)
    header = dict(architecture=ARCH,teacher=kind,seed=seed,epochs=spec.epochs,
                  archive=representations(),data=d.digest,batch=spec.batch,
                  implementation=signature(('fit.py','price.py')),
                  parents=len(d.groups),programs=len(labels),actions=len(d.rows))
    track = resume(dest,net,optimizer,normalizer,header)
    print('fit',kind,seed,header['parents'],header['actions'],len(track),flush=True)
    for epoch in range(len(track),spec.epochs):
        rate = .00018 + .0023*(.5+.5*math.cos(math.pi*epoch/spec.epochs))
        optimizer.param_groups[0]['lr'] = rate
        rng = np.random.default_rng(124611*seed+epoch)
        order = rng.permutation(len(d.groups))
        accum = np.zeros(5)
        t = cpu()
        batches = 0
        for j in range(0,len(order),spec.batch):
            ids = order[j:j+spec.batch]
            rows,k,owner,parent,n = d.minibatch(ids)
            y = labels[k]
            total = torch.from_numpy(d.value[k,4])
            prior_c,prior_q,tree,is_root = rows[:,SIZE:].unbind(dim=1)
            x = (rows[:,:SIZE]-norm[0])*norm[1]
            logratio = (net(x)+bias).clamp(*BOUNDS)
            factors = torch.exp(logratio)
            charge = factors[:,0]*prior_c
            future = factors[:,1]*prior_q
            pred = sum_by(charge,owner,len(k))
            roots = sum_by(future*is_root,owner,len(k))
            # The program area is measured. Approximate credit to a
            # subtree follows its fraction of the structural bill.
            teacher = tree*(y/total)[owner]
            size = sum_by(y,parent,len(n))/n
            def loss(a):
                e = (a-y)/size[parent].sqrt()
                centered = e-(sum_by(e,parent,len(n))/n)[parent]
                return e.square().mean(),centered.square().mean()
            absolute,within = loss(pred)
            initial,varied = loss(roots)
            credit = (torch.log(future)-torch.log(teacher)).square().mean()
            regular = (logratio-bias).square().mean()
            objective = absolute+3.5*within+.09*initial+.04*varied+2*credit+.20*regular
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(),3.)
            optimizer.step()
            accum += np.array([float(x.detach()) for x in
                               (objective,absolute,within,initial,credit)])
            batches += 1
        accum /= batches
        checked(np.isfinite(accum).all(),'invalid objective')
        track.append(dict(epoch=epoch+1,losses=accum.tolist(),lr=rate,cpu=cpu()-t))
        refresh(dest,net,optimizer,normalizer,header,track,epoch+1)
        print(kind,seed,epoch+1,np.round(accum,5).tolist(),round(cpu()-start,3),
              resource.getrusage(0).ru_maxrss,flush=True)
    reader = Price(dest/'price.npz')
    sample = d.rows[:512,:SIZE]
    with torch.no_grad():
        expected = torch.exp((net((sample-norm[0])*norm[1])+bias).clamp(*BOUNDS)).numpy()
    checked(np.allclose(expected,reader(sample.numpy()),atol=2e-5,rtol=2e-5),'export mismatch')
    print('done',kind,seed,reader.key,round(cpu()-start,3),flush=True)


def run(a):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    d = Examples(a.sources,a.limit)
    for seed in a.seed:
        for kind in a.kinds:
            train(a,d,kind,seed)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('sources',nargs='+',type=Path)
    p.add_argument('--kinds',nargs='+',choices=KINDS,default=['measured'])
    p.add_argument('--seed',type=int,nargs='+',default=[2753])
    p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--batch',type=int,default=20)
    p.add_argument('--limit',type=int)
    run(p.parse_args())
