"""Optimize first and best-of-three consequences from measured TRAIN sets."""
from portfolio import (
    Path, Portfolio, describe, load, nn, np, objective, save, selection,
    torch, require, sha, code as policy,
)
from collect_blocks import (
    argparse, json, random, raw, resource, stamp, time, zlib, Counter,
    code as collection,
)
from block_moves import Prefix
from block_price import observe
from collections import defaultdict
import math
import sqlite3


def code():
    return sha(Path(__file__).read_bytes()+(policy()+collection()).encode())


def data(path,n):
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    db.execute('begin')
    cfg = json.loads(db.execute('select config from header').fetchone()[0])
    require(cfg['fold']=='train' and cfg['start']==3200 and cfg['end']==3456
            and cfg['engine']==collection() and cfg['technology']==stamp(), 'foreign collection')
    samples = [[],[]]
    ids = []
    for idx,parent,part,blob in db.execute(
            'select idx,parent,fold,item from attempts where idx>=3200 and idx<? order by idx',
            (3200+n,)):
        row = json.loads(zlib.decompress(blob))
        require(part=='train' and idx==3200+len(ids) and row['parent']==parent
                and row['seal']==sha(raw(row['cells'])), 'changed parent')
        features = []
        encodings = []
        items = []
        labels = []
        for i,cell in enumerate(row['cells']):
            features.append(observe(cell))
            encodings.append(cell['encoding'])
            for key in ('line','root','offset'):
                rec = cell['plans'][key]
                items.append((i,Prefix(tuple(rec['jump'])),rec['score']))
                m = row['metrics'][rec['graph']]
                labels.append((m.get('area',0.),m.get('slack',-100.)))
        x,r = describe(features,encodings,items)
        area,slack = torch.tensor(labels,dtype=torch.float32).T
        valid = (area>0.) & (slack>=0.)
        require(bool((area>0.).any()),'empty measurements')
        norm = area/area[area>0.].median()
        # One training-only penalty, uniform across late or failed choices.
        cost = torch.where(valid,norm,norm.max()+.25)
        fold = int((idx-3200)%5==0)
        samples[fold].append((x,r,cost,valid))
        ids.append((idx,parent,fold,row['seal'],labels))
    db.close()
    require(len(ids)==n and len({v[1] for v in ids})==n and all(samples),'incomplete donors')
    meta = dict(config=cfg,seal=sha(raw(ids)),parents=n,
                sizes=[dict(parents=len(g),graphs=sum(len(s[2]) for s in g)) for g in samples])
    return (*samples,meta)


def batches(data,size,rng=None):
    groups = defaultdict(list)
    for item in data:
        groups[len(item[2])].append(item)
    batches = []
    for _,rows in sorted(groups.items()):
        if rng:
            rng.shuffle(rows)
        for i in range(0,len(rows),size):
            batches.append(rows[i:i+size])
    if rng:
        rng.shuffle(batches)
    for batch in batches:
        yield tuple(torch.stack(v) for v in zip(*batch,strict=True))


def train(model,optimizer,items,a,j):
    model.train()
    stat = Counter()
    rng = random.Random(a.seed*117+j)
    g = torch.Generator().manual_seed(a.seed*313+j)
    for x,r,cost,_ in batches(items,a.batch,rng):
        if a.mode=='shuffle':
            perm = torch.rand(cost.shape,generator=g).argsort(1)
            cost = cost.gather(1,perm)
        optimizer.zero_grad(set_to_none=True)
        first,pair = model(x,r)
        loss = objective(first,pair,cost,a.mode=='individual')
        require(torch.isfinite(loss), 'bad policy loss')
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        stat.update(loss=float(loss.detach())*len(x),norm=float(norm),batches=1,parents=len(x))
    require(stat['parents']==len(items),'training coverage')
    return dict(stat)


@torch.no_grad()
def assess(model,items):
    model.eval()
    stat = Counter()
    for x,r,cost,valid in batches(items,12):
        first,pair = model(x,r)
        ids = selection(first,pair)
        best = cost.min(1).values
        operating = valid.any(1)
        stat.update(parents=len(x),eligible=int(operating.sum()))
        for k in (1,3):
            chosen = ids[:,:k]
            paid = cost.gather(1,chosen).min(1).values
            ok = valid.gather(1,chosen).any(1)
            stat['loss'+str(k)] += float((paid-best).sum())
            stat['hits'+str(k)] += int(((paid==best)&operating).sum())
            stat['misses'+str(k)] += int((~ok&operating).sum())
    return dict(stat)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    t = time.process_time()
    tr,va,panel = data(a.data,a.n)
    cfg = dict(engine=code(),panel=panel,mode=a.mode,width=a.width,seed=a.seed,
               epochs=a.epochs,batch=a.batch,lr=a.lr)
    model = Portfolio(a.width,'set' if a.mode=='shuffle' else a.mode)
    optimizer = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.004,foreach=False)
    a.out.mkdir(parents=True,exist_ok=True)
    saved = a.out/'state.pt'
    history = []
    best = None
    print('training',sha(raw(cfg)),sum(p.numel() for p in model.parameters()),panel['sizes'],flush=True)
    if saved.is_file():
        state = torch.load(saved,map_location='cpu',weights_only=True)
        require(state['config']==cfg,'different checkpoint')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history,best = state['history'],state['best']
        print('resumed',len(history),flush=True)
    else:
        save(a.out/'initial.safetensors',model,dict(config=cfg,epoch=-1),True)
    for j in range(len(history),a.epochs):
        for group in optimizer.param_groups:
            group['lr'] = a.lr*(.15+.85*math.cos(math.pi*j/(2*a.epochs))**2)
        step = time.process_time()
        fit = train(model,optimizer,tr,a,j)
        valid = assess(model,va)
        score = (.4*valid['loss1']+.6*valid['loss3'])/valid['parents']
        if best is None or score<best[0]:
            best = (score,j)
            meta = dict(config=cfg,epoch=j)
            save(a.out/'best.safetensors',model,meta)
            save(a.out/'int8.safetensors',model,meta,True)
        cost = time.process_time()-step
        history.append(dict(fit=fit,valid=valid,cpu=cost,peak=resource.getrusage(0).ru_maxrss))
        tmp = saved.with_suffix('.tmp')
        torch.save(dict(config=cfg,model=model.state_dict(),optimizer=optimizer.state_dict(),
                        history=history,best=best),tmp)
        tmp.replace(saved)
        print(j,valid,best[1],round(cost,3),history[-1]['peak'],flush=True)
        if j+1==a.until:
            return
    results = {}
    for tag in ('best','int8','initial'):
        net,info = load(a.out/(tag+'.safetensors'))
        require(info['training']==dict(config=cfg,epoch=-1 if tag=='initial' else best[1]),
                'checkpoint mismatch')
        results[tag] = assess(net,va)
        print(tag,results[tag],flush=True)
    require(results['best']==history[best[1]]['valid'],'different replay')
    out = dict(config=cfg,history=history,selected=best,metrics=results,
               fit_cpu=sum(r['cpu'] for r in history),worker_cpu=time.process_time()-t,
               peak=resource.getrusage(0).ru_maxrss)
    (a.out/'metrics.json').write_bytes(raw(out)+b'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--mode',choices=('set','shuffle','individual','unary'),default='set')
    for k,v in dict(n=256,seed=69113,epochs=48,batch=12,width=32,lr=.003,until=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    a = p.parse_args()
    require(8<=a.n<=256 and 1<=a.batch<=24 and a.epochs>0,'parameters')
    run(a)
