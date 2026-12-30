"""Fit cell and block prices using group-preserving intervention batches.

Every fifth synthetic training parent is reserved for internal model
selection. All six cell implementations, partial switches and final
networks of a parent stay together. The separate 128-parent contest is
never loaded by this trainer.
"""
from block_price import (
    Surface, Path, observe, combine, load, save, estimate, np, require, sha,
    torch, nn, F, code as prediction,
)
from block_math import Prefix, design, direct, time_metric, dataclass
from collect_blocks import (
    argparse, json, random, raw, resource, stamp, time, zlib, Counter,
    code as collection,
)
from collections import defaultdict
import math
import sqlite3


def code():
    return sha(Path(__file__).read_bytes()+prediction().encode())


@dataclass
class Lesson:
    width: int
    cells: list
    addresses: torch.Tensor
    split: torch.Tensor
    usage: torch.Tensor
    line: torch.Tensor
    y: torch.Tensor


def dataset(a):
    db = sqlite3.connect(a.data.resolve().as_uri()+'?mode=ro',uri=True)
    db.execute('begin')
    cfg = json.loads(db.execute('select config from header').fetchone()[0])
    require(cfg['fold']=='train' and cfg['start']==3200 and cfg['end']==3456
            and cfg['engine']==collection() and cfg['technology']==stamp(), 'changed collection')
    bank = [[],[]]
    manifest = []
    for idx,parent,part,blob in db.execute(
            'select idx,parent,fold,item from attempts where idx>=3200 and idx<? order by idx',
            (3200+a.n,)):
        row = json.loads(zlib.decompress(blob))
        require(part=='train' and idx==3200+len(manifest) and row['parent']==parent
                and row['seal']==sha(raw(row['cells'])), 'broken donor')
        features = []
        ids = []
        programs = []
        targets = []
        linear = []
        for cell in row['cells']:
            addr = len(features)
            features.append(observe(cell))
            seen = set()
            for name,rec in sorted(cell['plans'].items()):
                h = rec['graph']
                if h in seen:
                    continue
                seen.add(h)
                m = row['metrics'][h]
                if 'area' not in m:
                    continue
                y = (m['area'],2.-m['slack'])
                require(min(y)>0 and max(y)<1.e5,'invalid mapping')
                programs.append(Prefix(tuple(rec['jump'])))
                targets.append(y)
                ids.append(addr)
                linear.append(name=='line')
        require(len(targets)>=2 and sum(linear)>=2,'insufficient observations')
        split,demand = design(row['width']-1, programs, a.loss=='separate')
        sample = Lesson(row['width'],features,torch.tensor(ids),split,demand,
                        torch.tensor(linear),torch.tensor(targets,dtype=torch.float64))
        fold = int((idx-3200)%5==0)
        bank[fold].append(sample)
        manifest.append((idx,parent,fold,row['seal'],targets))
    db.close()
    require(len(manifest)==a.n==len({v[1] for v in manifest}) and all(bank),'incomplete training panel')
    meta = dict(config=cfg,seal=sha(raw(manifest)),parents=a.n,
                sizes=[dict(donors=len(s),cells=sum(len(x.cells) for x in s),
                            graphs=sum(len(x.y) for x in s)) for s in bank])
    return (*bank,meta)


def batches(data, limit, rng=None):
    groups = defaultdict(list)
    for item in data:
        groups[item.width].append(item)
    result = []
    for w,rows in sorted(groups.items()):
        if rng:
            rng.shuffle(rows)
        for i in range(0,len(rows),limit):
            result.append(rows[i:i+limit])
    if rng:
        rng.shuffle(result)
    return result


def predictions(model,rows):
    cells = []
    chosen = []
    for row in rows:
        chosen.append(row.addresses+len(cells))
        cells.extend(row.cells)
    args = combine(cells)
    terms = estimate(args) if model is None else model(args)
    indices = torch.cat(chosen)
    values = direct(terms.cut(indices),torch.cat([x.split for x in rows]),
                    torch.cat([x.usage for x in rows]))
    result = time_metric(*values,terms.beta)
    require(torch.isfinite(result).all() and (result>0).all(),'invalid forecast')
    return result.split([len(x.y) for x in rows])


def penalty(delay, threshold=1.84):
    return 2.4*F.relu(delay-threshold).square()+.8*F.relu(delay-1.98)


def loss(x, row, shuffle):
    y = row.y
    if shuffle:
        index = list(range(len(x)))
        shuffle.shuffle(index)
        y = y[index]
    p,q = x.log(), y.log()
    absolute = F.smooth_l1_loss(p,q,beta=.04)
    a,b = torch.triu_indices(len(x),len(x),1)
    d,e = p[a]-p[b],q[a]-q[b]
    weights = x.new_tensor([1.,.6])
    local = (row.addresses[a]==row.addresses[b]).double()[:,None]
    line = (row.line[a]&row.line[b]).double()[:,None]
    emphasis = 1.+.5*local+.5*line
    paired = F.smooth_l1_loss(weights*d,weights*e,beta=.035,reduction='none')
    rank = F.softplus(-e.sign()*weights*d*23.)*(e.abs()>.004)
    # Soft preference for inexpensive timing-feasible hardware. The hard
    # 2 ns cutoff is always applied to the actual measured circuit.
    forecast = p[:,0]+penalty(x[:,1])
    utility = q[:,0]+.28*(y[:,1]>2)+.5*F.relu(y[:,1]-2.)
    decision = -((-utility/.04).softmax(0)*(-forecast/.04).log_softmax(0)).sum()
    return absolute+(emphasis*(2.1*paired+.04*rank)).mean()+.009*decision


def train(a, model, rows, epoch, optimizer):
    rng = random.Random(a.seed+1559*epoch)
    shuffle = random.Random(a.seed+733*epoch) if a.loss=='shuffle' else None
    model.train()
    summary = Counter()
    for items in batches(rows,a.batch,rng):
        optimizer.zero_grad(set_to_none=True)
        values = predictions(model,items)
        objective = torch.stack([loss(x,row,shuffle) for x,row in zip(values,items,strict=True)]).mean()
        require(torch.isfinite(objective),'objective')
        objective.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        summary.update(value=float(objective.detach())*len(items),
                       parents=len(items),batches=1,norm=float(norm))
    require(summary['parents']==len(rows),'training batch')
    return dict(summary)


@torch.no_grad()
def assess(model, rows):
    if model is not None:
        model.eval()
    z = Counter()
    for batch in batches(rows,6):
        for x,row in zip(predictions(model,batch),batch,strict=True):
            y = row.y
            a,b = torch.triu_indices(len(x),len(x),1)
            t = y[a]-y[b]
            correct = (x[a]-x[b])*t>0
            line = row.line[a]&row.line[b]
            within = row.addresses[a]==row.addresses[b]
            z.update(donors=1,graphs=len(x),area=float((x[:,0].log()-y[:,0].log()).abs().sum()),
                     timing=float((x[:,1]-y[:,1]).abs().sum()))
            for j,key in enumerate(('area','delay')):
                valid = t[:,j].abs()>.0001
                for group,flag in [('',valid),('cell_',line&valid),('prefix_',within&valid)]:
                    z[group+key+'_pairs'] += int(flag.sum())
                    z[group+key+'_rank'] += int((correct[:,j]&flag).sum())
            order = torch.argsort(x[:,0].log()+penalty(x[:,1]),stable=True)
            live = y[:,1]<=2.
            if not live.any():
                continue
            z['eligible'] += 1
            best = y[live,0].min()
            for k in (1,3):
                ix = order[:k]
                feasible = y[ix,0][live[ix]]
                if not len(feasible):
                    z['miss'+str(k)] += 1
                else:
                    z['hit'+str(k)] += int(feasible.min()==best)
                    z['regret'+str(k)] += float(feasible.min()/best-1.)
    return dict(z)


def rates(m):
    z = Counter(m)
    out = [z['area']/z['graphs'],z['timing']/z['graphs']]
    for k in ('area','delay','cell_area','prefix_area'):
        out.append(z[k+'_rank']/max(1,z[k+'_pairs']))
    out += [z['hit'+str(k)]/max(1,z['eligible']) for k in (1,3)]
    return [round(x,7) for x in out]


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    start = time.process_time()
    tr,va,panel = dataset(a)
    cfg = dict(engine=code(),panel=panel,loss=a.loss,width=a.width,seed=a.seed,
               epochs=a.epochs,batch=a.batch,lr=a.lr)
    model = Surface(a.width,'trace' if a.loss=='trace' else 'full')
    optimizer = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.003,foreach=False)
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
        tick = time.process_time()
        fit = train(a,model,tr,j,optimizer)
        valid = assess(model,va)
        numbers = rates(valid)
        score = numbers[0]+.50*numbers[1]-.08*(numbers[2]+numbers[3])-.04*numbers[4]
        if best is None or score<best[0]:
            best = (score,j)
            meta = dict(config=cfg,epoch=j)
            save(a.out/'best.safetensors',model,meta)
            save(a.out/'int8.safetensors',model,meta,True)
        cost = time.process_time()-tick
        history.append(dict(fit=fit,valid=valid,cpu=cost,peak=resource.getrusage(0).ru_maxrss))
        tmp = saved.with_suffix('.tmp')
        torch.save(dict(config=cfg,model=model.state_dict(),optimizer=optimizer.state_dict(),
                        history=history,best=best),tmp)
        tmp.replace(saved)
        print(j,numbers,best[1],round(cost,3),history[-1]['peak'],flush=True)
        if j+1==a.until:
            return
    metrics = {}
    for tag in ('best','int8','initial'):
        net,info = load(a.out/(tag+'.safetensors'))
        require(info['training']==dict(config=cfg,epoch=-1 if tag=='initial' else best[1]),
                'checkpoint mismatch')
        metrics[tag] = assess(net,va)
        print(tag,rates(metrics[tag]),flush=True)
    require(metrics['best']==history[best[1]]['valid'],'different replay')
    if a.loss!='separate':
        metrics['analytic'] = assess(None,va)
        print('analytic',rates(metrics['analytic']),flush=True)
    out = dict(config=cfg,history=history,selected=best,metrics=metrics,
               fit_cpu=sum(r['cpu'] for r in history),worker_cpu=time.process_time()-start,
               peak=resource.getrusage(0).ru_maxrss)
    (a.out/'metrics.json').write_bytes(raw(out)+b'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--loss',choices=('joint','shuffle','separate','trace'),default='joint')
    for k,v in dict(n=256,seed=69117,epochs=36,batch=6,width=32,lr=.0025,until=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    a = p.parse_args()
    require(8<=a.n<=256 and 1<=a.batch<=12 and a.epochs>0,'experiment size')
    run(a)
