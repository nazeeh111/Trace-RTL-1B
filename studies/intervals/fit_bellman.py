"""Fit exact continuation values and isolate credit to the first decision.

The second policy is identical for delayed, myopic, shuffled and cold
first players. The direct control scores final graphs in one step.
Evaluation splits by whole parent, keeping all cells and descendants on
one side of the split. Neither policy is tuned on the later trial.
"""
from bellman import (
    Path, Player, backup, decide, estimated, load, nn, np, objective, require,
    save, sha, torch, code as policy,
)
from journeys import features_for
from collect_journeys import (
    Counter, argparse, json, raw, resource, stamp, time, zlib, code as observation,
)
from collections import defaultdict
import math
import random
import sqlite3

MODES = ('second','delayed','myopic','shuffle','direct')


def code():
    return sha(Path(__file__).read_bytes()+(policy()+observation()).encode())


def sample(view,metrics):
    x,y,z = features_for(view)
    nominal = view['roots'][view['default']]
    reference = metrics[nominal].get('area')
    require(reference and reference>0.,'no designated scale')
    def cost(key):
        m = metrics[key]
        # The training penalty is constant and therefore cannot leak a
        # delayed outcome into any immediate price.
        return m['area']/reference if m.get('slack',-1.)>=0. else 1.5
    bills = [[cost(h) for h in [a['first'],*a['ends']]] for a in view['branches']]
    direct = [cost(h) for h in [nominal,*view['final']]]
    return x,y,z,torch.tensor(bills),torch.tensor(direct)


def source(path,n):
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    db.execute('begin')
    cfg = json.loads(db.execute('select config from header').fetchone()[0])
    require(cfg['fold']=='train' and cfg['start']==3200 and cfg['end']==3456
            and cfg['engine']==observation() and cfg['technology']==stamp(), 'foreign data')
    return db,cfg,db.execute('select idx,parent,fold,item from attempts where idx>=3200 and '
                             'idx<? order by idx',(3200+n,))


def data(path,n):
    db,cfg,rows = source(path,n)
    ids = []
    folds = [defaultdict(list),defaultdict(list)]
    counts = [Counter(),Counter()]
    for idx,parent,part,blob in rows:
        v = json.loads(zlib.decompress(blob))
        view = v['view']
        metrics = v['metrics']
        require(part=='train' and idx==3200+len(ids)==v['index'] and v['parent']==parent
                and sha(raw(view))==v['seal'] and v['symbolic']>0
                and set(metrics)==set(view['catalog']), 'unmatched observation')
        side = int((idx-3200)%5==0)
        samples = sample(view,metrics)
        folds[side][view['width']].append(samples)
        costs = samples[-2]
        ids.append((idx,parent,side,v['seal'],sha(raw(metrics))))
        counts[side].update(parents=1,graphs=len(metrics),first=len(costs),
                            completions=costs[:,1:].numel())
    db.close()
    require(len(ids)==n and len({r[1] for r in ids})==n and all(folds), 'incomplete data')
    panel = dict(config=cfg,seal=sha(raw(ids)),parents=n,sizes=list(map(dict,counts)))
    stack = lambda group: {w:tuple(torch.stack(col) for col in zip(*items,strict=True))
                           for w,items in sorted(group.items())}
    return stack(folds[0]),stack(folds[1]),panel


def means(data):
    """No-context empirical policy with the same action vocabulary."""
    tables = {}
    for w,items in sorted(data.items()):
        bill = items[-2].mean(0)
        active = bill[:,1:]
        idx = int(active.flatten().argmin())
        i,j = divmod(idx,active.shape[1])
        tables[str(w)] = dict(parents=len(items[0]),first=i,second=j,
                              mean_cost=round(float(active[i,j]),7))
    return tables


def batches(data,size,rng=None):
    todo = []
    for w,items in sorted(data.items()):
        ids = list(range(len(items[0])))
        if rng:
            rng.shuffle(ids)
        for j in range(0,len(ids),size):
            todo.append((w,torch.tensor(ids[j:j+size])))
    if rng:
        rng.shuffle(todo)
    for w,ids in todo:
        yield tuple(v[ids] for v in data[w])


def attach(data,second):
    result = {}
    with torch.no_grad():
        for w,items in sorted(data.items()):
            y = items[1]
            prediction = torch.cat([second(batch) for batch in y.split(12)]) if second else None
            result[w] = (*items,prediction if second else torch.zeros(y.shape[:-1]))
    return result


def targets(batch,mode,rng=None):
    first,second,direct,cost,final,values = batch
    if mode=='second':
        return second,cost,cost[...,1:]
    if mode=='direct':
        return direct,final,final[...,1:]
    natural,active = backup(values,cost,final[:,0],mode=='myopic')
    if mode=='shuffle' and rng is not None:
        # Keep the explicit hold label. Break the alignment of first
        # choices and continuation values *within* the same donor.
        order = torch.rand(active.shape,generator=rng).argsort(1)
        active = active.gather(1,order)
        natural = torch.cat((natural[:,:1],natural[:,1:].gather(1,order)),1)
    return first,natural,active


def fit(model,optimizer,items,a,j,mode):
    model.train()
    stat = Counter()
    rng = random.Random(a.seed*117+j)
    g = torch.Generator().manual_seed(a.seed*313+j)
    for batch in batches(items,a.batch,rng):
        x,natural,active = targets(batch,mode,g)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = objective(logits,natural,active)
        require(torch.isfinite(loss), 'nonfinite loss')
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        stat.update(loss=float(loss.detach())*len(x),norm=float(norm),batches=1,parents=len(x))
    require(stat['parents']==sum(len(v[0]) for v in items.values()),'training coverage')
    return dict(stat)


@torch.no_grad()
def assess(model,items,mode):
    model.eval()
    stat = Counter()
    for batch in batches(items,12):
        x,natural,active = targets(batch,mode)
        logits = model(x)
        stat.update(parents=len(x))
        for label,scores,price in (('natural',logits,natural),('active',logits[...,1:],active)):
            best = price.amin(-1)
            index = scores.argmax(-1,keepdim=True)
            chosen = price.gather(-1,index).squeeze(-1)
            mean = estimated(scores,price)
            # Each donor receives unit weight regardless of branching.
            aggregate = lambda t: float(t.reshape(len(x),-1).double().mean(1).sum())
            stat[label+'_regret'] += aggregate(chosen-best)
            stat[label+'_expected'] += aggregate(mean-best)
            stat[label+'_ties_or_hits'] += aggregate(chosen==best)
            if label=='natural':
                stat['halted'] += aggregate(index==0)
    score = sum(v for k,v in stat.items() if k.endswith(('_regret','_expected')))
    return dict(stat,criterion=score/(4*stat['parents']))


def run(a,mode,tr,va,panel,dependency):
    torch.manual_seed(a.seed)
    start = time.process_time()
    cfg = dict(engine=code(),panel=panel,mode=mode,width=a.width,seed=a.seed,epochs=a.epochs,
               batch=a.batch,lr=a.lr,second=dependency)
    model = Player(a.width)
    optimizer = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.004,foreach=False)
    out = a.folder/('bellman-'+mode)
    out.mkdir(parents=True,exist_ok=True)
    saved = out/'state.pt'
    history = []
    best = None
    print('training',mode,sha(raw(cfg)),sum(p.numel() for p in model.parameters()),flush=True)
    if saved.is_file():
        state = torch.load(saved,map_location='cpu',weights_only=True)
        require(state['config']==cfg, 'different checkpoint')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history,best = state['history'],state['best']
        print('resumed',len(history),flush=True)
    else:
        save(out/'initial.safetensors',model,dict(config=cfg,epoch=-1),True)
    for j in range(len(history),a.epochs):
        for group in optimizer.param_groups:
            group['lr'] = a.lr*(.15+.85*math.cos(math.pi*j/(2*a.epochs))**2)
        step = time.process_time()
        train = fit(model,optimizer,tr,a,j,mode)
        valid = assess(model,va,mode)
        score = valid['criterion']
        if best is None or score<best[0]:
            best = (score,j)
            meta = dict(config=cfg,epoch=j)
            save(out/'best.safetensors',model,meta)
            save(out/'int8.safetensors',model,meta,True)
        history.append(dict(fit=train,valid=valid,cpu=time.process_time()-step,
                            peak=resource.getrusage(0).ru_maxrss))
        tmp = saved.with_suffix('.tmp')
        torch.save(dict(config=cfg,model=model.state_dict(),optimizer=optimizer.state_dict(),
                        history=history,best=best),tmp)
        tmp.replace(saved)
        print(j,round(score,7),best[1],round(history[-1]['cpu'],3),history[-1]['peak'],flush=True)
        if j+1==a.until:
            return False
    results = {}
    for tag in ('best','int8','initial'):
        policy_net,info = load(out/(tag+'.safetensors'))
        require(info['training']==dict(config=cfg,epoch=-1 if tag=='initial' else best[1]),
                'checkpoint mismatch')
        results[tag] = assess(policy_net,va,mode)
        print(mode,tag,results[tag],flush=True)
    require(results['best']==history[best[1]]['valid'], 'different replay')
    report = dict(config=cfg,history=history,selected=best,metrics=results,
                  fit_cpu=sum(r['cpu'] for r in history),worker_cpu=time.process_time()-start,
                  peak=resource.getrusage(0).ru_maxrss)
    (out/'metrics.json').write_bytes(raw(report)+b'\n')
    return True


def main(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tr,va,panel = data(a.data,a.n)
    print('panel',panel['sizes'],flush=True)
    a.folder.mkdir(parents=True,exist_ok=True)
    prior = dict(config=dict(panel=panel,engine=code()),tables=means(tr))
    (a.folder/'bellman-means.json').write_bytes(raw(prior)+b'\n')
    unlabeled = attach(tr,None),attach(va,None)
    second = dependency = None
    for mode in MODES:
        uses_policy = mode in ('delayed','shuffle')
        values = (attach(tr,second),attach(va,second)) if uses_policy else unlabeled
        if not run(a,mode,*values,panel,dependency if uses_policy else None):
            return
        if mode=='second':
            path = a.folder/'bellman-second/int8.safetensors'
            second,_ = load(path)
            dependency = sha(path.read_bytes())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('folder',type=Path)
    for k,v in dict(n=256,seed=69373,epochs=48,batch=12,width=32,lr=.0024,until=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    a = p.parse_args()
    require(8<=a.n<=256 and 1<=a.batch<=24 and a.epochs>0,'parameters')
    main(a)
