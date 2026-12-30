"""Learn which counterfactual continuation is worth constructing."""
from argparse import ArgumentParser
from pathlib import Path
import gzip
import json
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from contrasts import WIDTH,STRUCT
from domain import PARTS,checked,cpu,raw,sha
from fit_pairs import Ledger
from mapping import signature
from opportunity import ARCH,paired,decode,Opportunity


def program():
    return signature(('opportunity.py','fit_opportunity.py','fit_pairs.py','contrasts.py'))


def train(d,mode,seed,epochs,ids):
    start = cpu()
    torch.manual_seed(seed)
    active = d.observed[:,1:]
    x = paired(d.x)
    subset = x[ids][active[ids]].astype(np.float64)
    scale = 1./np.maximum(.10,subset.std(axis=0))
    if mode.startswith('blind'):
        scale[STRUCT:WIDTH] = 0.
        scale[WIDTH+STRUCT:] = 0.
    norm = np.stack([subset.mean(axis=0),scale]).astype(np.float32)
    samples = torch.from_numpy((x-norm[0])*norm[1])
    truth = d.targets(mode,seed)
    if 'gated' in mode:
        # The one-question branch will discard an answer that fails to
        # reduce the AIG count. Predict utility after that decision.
        truth = np.where(d.nodes<d.nodes[:,:1],truth,truth[:,:1])
    delta = torch.from_numpy((truth[:,:1]-truth[:,1:]).astype(np.float32))
    effects = torch.stack([delta,-delta],dim=2).clamp(0.,4.)
    win = (effects>0.).float()
    used = torch.from_numpy(active.astype(np.float32)).unsqueeze(2)
    net = nn.Sequential(nn.Linear(ARCH[0],24),nn.ReLU(),nn.Linear(24,12),nn.ReLU(),nn.Linear(12,4))
    nn.init.zeros_(net[-1].weight)
    with torch.no_grad():
        net[-1].bias.copy_(torch.tensor([-.7,-.1,-.45,-.1]))
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.03,foreach=False)
    hist = []
    for epoch in range(epochs):
        lr = .00020+.0025*(.5+.5*math.cos(math.pi*epoch/epochs))
        optimizer.param_groups[0]['lr'] = lr
        order = torch.from_numpy(np.random.default_rng(1409*seed+epoch).permutation(ids))
        scores = np.zeros(3)
        n = 0
        for b in order.split(96):
            optimizer.zero_grad(set_to_none=True)
            y = net(samples[b])
            log_amount = y[:,:,1::2].clamp(-2.5,2.)
            sign = F.binary_cross_entropy_with_logits(y[:,:,::2],win[b],reduction='none')
            # Positive-part magnitude is a conditional mean. The score
            # below has derivative exp(log_amount)-observed magnitude.
            value = torch.exp(log_amount)-effects[b]*log_amount
            q = used[b]/used[b].sum()
            prob = (q*sign).sum()
            size = (q*win[b]*value).sum()
            loss = prob+.75*size+.02*(q*y.square()).sum()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),4.)
            optimizer.step()
            scores += [float(z.detach()) for z in (loss,prob,size)]
            n += 1
        checked(np.isfinite(scores).all(),'invalid objective')
        hist.append(dict(epoch=epoch+1,lr=lr,losses=(scores/n).tolist()))
    with torch.no_grad():
        answers = decode(net(samples).numpy())
    return net,norm,answers,hist,cpu()-start


def save(d,mode,args):
    net,norm,out,hist,elapsed = train(d,mode,args.seed,args.epochs,np.arange(d.states))
    dest = args.destination/f'query-{mode}-{args.seed}'
    dest.mkdir(parents=True,exist_ok=True)
    meta = dict(parents=d.origins,states=d.states,observations=int(d.observed[:,1:].sum()),
                seed=args.seed,epochs=args.epochs,objective=mode,source=d.key,
                architecture=ARCH,program=program())
    weights = dict(header=np.frombuffer(raw(meta),np.uint8),norm=norm)
    for i,layer in enumerate(net[::2]):
        weights[f'w{i}'] = layer.weight.detach().numpy().T.copy()
        weights[f'b{i}'] = layer.bias.detach().numpy().copy()
    np.savez(dest/'price.npz',**weights)
    model = Opportunity(dest/'price.npz')
    recovered = model.forward(paired(d.x).reshape(-1,ARCH[0])).reshape(out.shape)
    checked(np.allclose(recovered,out,atol=2.e-5,rtol=2.e-5),'query export')
    (dest/'training.json').write_bytes(raw(dict(cpu=elapsed,training=hist)))
    print('fit',mode,model.key,round(elapsed,3),hist[-1],flush=True)


def score(d,records,ranks,count):
    state = 0
    selected = []
    for r in records:
        bucket = []
        candidates = r['labels']
        baseline = candidates[r['baseline']]
        for p in r['points']:
            alternatives = p['options'][1:]
            if not all(candidates[x['aig']]['metrics'].get('slack',-1.)>=0.
                       for x in p['options']):
                continue
            j = int(np.argmax(ranks[state,:len(alternatives)]))
            winner = candidates[alternatives[j]['aig']]
            gain = baseline['metrics']['area']-winner['metrics']['area']
            bucket.append((float(ranks[state,j]),state,gain,
                           baseline['score'][0]-winner['score'][0],
                           baseline['virtual']-winner['virtual']))
            state += 1
        queries = sorted(bucket,key=lambda x:(-x[0],x[1]))[:count]
        def save(index):
            return max([(0.,0,0.,0.,0.)]+queries,key=lambda x:x[index])[2]
        selected.append([save(2),save(3),save(4),sum(x[2] for x in queries),
                         sum(x[2]>0 for x in queries)])
    checked(state==d.states,'query diagnostic alignment')
    return dict(zip(['best_including_factual','nodes_choice','virtual_choice','sum_changes',
                     'profitable'],np.mean(selected,axis=0).tolist()))


def diagnostic(d,args):
    records = json.loads(gzip.decompress(args.ledger.read_bytes()))['records']
    predictive = {}
    checkpoints = args.destination/'folds'
    checkpoints.mkdir(exist_ok=True,parents=True)
    folds = np.array([PARTS['fit'].index(f)%5 for f in d.family])
    gap = d.raw_price[:,1:]-d.raw_price[:,:1]
    costs = {}
    nominal = dict(hand=-gap,impact=np.broadcast_to(d.scales,gap.shape)-gap*.1,
                   joint=.8*(d.removable[:,1:]-d.removable[:,:1])-gap,
                   oracle=d.y[:,:1]-d.y[:,1:])
    for k in args.kinds:
        values = np.zeros((d.states,2,2))
        costs[k] = 0.
        for j in range(5):
            train_indices = np.flatnonzero(folds!=j)
            held = np.flatnonzero(folds==j)
            key = sha(raw([d.key,program(),args.epochs,args.seed,k,j]))
            out = checkpoints/(key+'.json')
            if out.is_file():
                packed = json.loads(out.read_bytes())
            else:
                _,_,y,_,cost = train(d,k,args.seed,args.epochs,train_indices)
                packed = dict(values=y[held].tolist(),fit_cpu=cost)
                tmp = out.with_suffix('.tmp')
                tmp.write_bytes(raw(packed))
                tmp.replace(out)
            cost = packed['fit_cpu']
            costs[k] += cost
            values[held] = packed['values']
            print(k,j,len(held),round(cost,3),flush=True)
        risk = 1. if 'gated' in k else .25
        predictive[k] = d.scales*(values[:,:,0]-risk*values[:,:,1])
        predictive[k+'_positive'] = d.scales*values[:,:,0]
    groups = {}
    for b in (1,2,3):
        groups[str(b)] = {name:score(d,records,p,b) for name,p in (nominal|predictive).items()}
    payload = dict(source=d.key,program=program(),groups=groups,cpu=costs,
                   seed=args.seed,epochs=args.epochs)
    args.destination.mkdir(parents=True,exist_ok=True)
    (args.destination/'query-validation.json').write_text(json.dumps(payload,sort_keys=True,indent=2)+'\n')
    for k,v in groups['2'].items():
        print(k,v,flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('ledger',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--kinds',nargs='+',default=['measured','blind','shuffle','proxy'],
                   choices=['measured','blind','shuffle','proxy','blind-shuffle','blind-proxy',
                            'gated','blind-gated','gated-shuffle','gated-proxy',
                            'blind-gated-proxy','blind-gated-shuffle'])
    p.add_argument('--epochs',type=int,default=24)
    p.add_argument('--seed',type=int,default=6007)
    p.add_argument('--diagnostic',action='store_true')
    p.add_argument('--pilot',action='store_true')
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    d = Ledger(a.ledger,a.pilot)
    if a.diagnostic:
        diagnostic(d,a)
    else:
        for k in a.kinds:
            save(d,k,a)
