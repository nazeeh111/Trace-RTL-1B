"""Small isolated-wire estimator with matched interventions."""
from pathlib import Path
import argparse
from collections import Counter
import gzip
import json
import random
import numpy as np
import torch
from torch import nn
from domain import checked, cpu, raw, sha
from mapping import signature
from surrogate import Value, describe, Costs, Grammar


def read(path):
    data = gzip.decompress(path.read_bytes())
    record = json.loads(data)
    x,y,parents = [],[],[]
    for t in record['entries']:
        m = t['metrics']
        if not m.get('cec') or m.get('slack',-1.)<0:
            continue
        v = t['truth']
        c = Costs(Grammar(t['n'],(v,)))
        features,prior = describe(c,v)
        x.append(features)
        y.append([m['area'],prior,t['arity'],t['virtual'],.84*t['price']])
        parents.append(t['parent'])
    return np.array(x,np.float32),np.array(y,np.float32),sha(data),len(set(parents))


def fit(x,labels,stamp,parents,kind,seed,epochs,path):
    torch.manual_seed(seed)
    t = cpu()
    y = labels.copy()
    if kind=='proxy':
        y[:,0] = y[:,3]
    elif kind=='structural':
        y[:,0] = y[:,4]
    elif kind=='shuffle':
        r = np.random.default_rng(seed+8191)
        for k in range(4,8):
            rows = np.where(y[:,2]==k)[0]
            y[rows,0] = y[r.permutation(rows),0]
    mean = x.mean(0)
    scale = 1./np.maximum(.05,x.std(0))
    if kind=='blind':
        scale[10:] = 0.
    data = torch.from_numpy((x-mean)*scale)
    target = torch.from_numpy(np.log(y[:,0]/y[:,1]))
    net = nn.Sequential(nn.Linear(35,36),nn.ReLU(),nn.Linear(36,16),nn.ReLU(),nn.Linear(16,1))
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.015,foreach=False)
    loss = nn.SmoothL1Loss(beta=.2)
    log = []
    for epoch in range(epochs):
        for group in torch.randperm(len(data)).split(96):
            opt.zero_grad(set_to_none=True)
            z = net(data[group]).view(-1)
            objective = loss(z,target[group])
            objective.backward()
            opt.step()
        if epoch%10==0 or epoch+1==epochs:
            with torch.no_grad():
                err = float(torch.abs(net(data).view(-1)-target).mean())
            log.append((epoch+1,err))
    dest = path/f'{kind}-{seed}'
    dest.mkdir(parents=True,exist_ok=True)
    header = dict(seed=seed,iterations=epochs,objective=kind,source=stamp,
                  cones=len(data),parents=parents,program=signature(('fit_cones.py','surrogate.py')))
    weights = dict(normal=np.stack((mean,scale)),header=np.frombuffer(raw(header),np.uint8))
    for i,l in enumerate(net[::2]):
        weights[f'w{i}'] = l.weight.detach().numpy().T.copy()
        weights[f'b{i}'] = l.bias.detach().numpy().copy()
    np.savez(dest/'value.npz',**weights)
    packed = Value(dest/'value.npz')
    with torch.no_grad():
        expected = torch.exp(net(data).view(-1).clamp(-1.7,.7)).numpy()
    checked(np.allclose(packed.infer(x),expected,rtol=2e-5,atol=2e-5),'value replay')
    (dest/'history.json').write_bytes(raw(dict(log=log,cpu=cpu()-t)))
    print(kind,seed,len(data),parents,packed.key,log[-1],round(cpu()-t,3),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('labels',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--seed',type=int,default=4759)
    p.add_argument('--epochs',type=int,default=64)
    p.add_argument('--kinds',nargs='+',default=['measured','blind','shuffle','proxy'],
                   choices=['measured','blind','shuffle','proxy','structural'])
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args = read(a.labels)
    for k in a.kinds:
        fit(*args,k,a.seed,a.epochs,a.dest)
