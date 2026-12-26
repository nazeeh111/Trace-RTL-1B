"""Predict *placement* cost from the fanout and Liberty loads of a program.

Models have no routing or verification authority. This module takes no RTL.
Per-gate load and sizing labels come from full, functionally checked programs.
"""
from fit import torch, np, HERE, Path, digest, check, cpu
from actions import cost, UNIT, LIB_HASH, areas
from hardware import library
from placement import restore, verilog
from generative import KINDS, nn, F, sum_at
from functools import lru_cache
from safetensors.torch import save_file, load_file
import sqlite3
import json
import hashlib
import math
import os
import re
import time
import zlib
import argparse
import resource
import collections

CLASSES=KINDS[1:]+['INV_X1']


@lru_cache(None)
def caps():
    path=Path(os.environ['LIB'])
    check(digest(path)==LIB_HASH,'library revision')
    answer={}
    for raw in path.read_text().split('  cell (')[1:]:
        gate=raw.split(')')[0]
        if gate not in library():continue
        group={}
        for pin in raw.split('\tpin (')[1:]:
            fields=re.findall(r'(?:^|\s)(?:max_)?capacitance\s*:\s*([\d.]+)\s*;',pin)
            check(len(fields)==1 and float(fields[0])>0,'pin load declaration')
            group[pin.split(')')[0]]=float(fields[0])
        order,output,_=library()[gate]
        answer[gate]=tuple(group[k] for k in order),group[output]
    check(set(CLASSES+['BUF_X1'])<=set(answer),'missing load')
    return answer


def features(net,side):
    p,q,cells=net
    table=caps()
    fixed=cost('BUF_X1')
    consumers=collections.Counter(q)
    outputs=consumers.copy()
    load=collections.Counter({v:n*table['BUF_X1'][0][0] for v,n in outputs.items()})
    depth={'0':0,'1':0,**dict.fromkeys(p,0)}
    width={'0':0,'1':0,**dict.fromkeys(p,1)}
    src={}
    for k,*pins,dst in cells:
        check(k in CLASSES and dst not in depth,'cell sequence')
        depth[dst]=1+max(depth[x] for x in pins)
        width[dst]=min(1024,sum(width[x] for x in pins))
        consumers.update(pins)
        src[dst]=k
        for x,cap in zip(pins,table[k][0],strict=True):
            load[x]+=cap
    back=dict.fromkeys(q,0)
    for k,*pins,dst in reversed(cells):
        for x in pins:back[x]=max(back.get(x,0),back[dst]+1)
    used=sum(consumers[x]>0 for x in p)
    base=sum(cost(k) for k,*_ in cells)+fixed*(used+len(q))
    check(cells and side>0,'empty program')
    def risk(x):
        # Buffer at each used interface input. Exclude wire capacitance
        # here so that the measured placement targets can learn it.
        return load[x]/table[src.get(x,'BUF_X1')][1]
    entry=[risk(v) for v in p if consumers[v]]
    risk_in=max(entry,default=0.)
    rows=[]
    prices=0
    inv='INV_X1'
    for k,*pins,x in cells:
        fan=consumers[x]
        acc=load[x]
        limit=table[k][1]
        # Independent single-step estimate. Include the same headroom
        # as the comparison flow, with no access to placement labels.
        extra=0
        if risk(x)>.87:
            for drive in (2,4,8,16,32):
                name=k[:-1]+str(drive)
                if name not in table:continue
                extra=cost(name)-cost(k)
                if table[name][1]*.87>=acc:break
        prices+=extra
        fields=[math.log1p(fan),math.log1p(outputs[x]),math.log1p(acc),math.log1p(limit),
                risk(x),max(0.,risk(x)-.7),float(risk(x)>.87),extra/4,
                math.log1p(depth[x]),math.log1p(back[x]),math.log1p(width[x]),len(pins)/4,
                math.log1p(max(consumers[v] for v in pins)),max(risk(v) for v in pins),
                sum(1 for v in pins if v not in src)/len(pins),float(k==inv),
                math.log1p(len(cells)),math.log1p(used),math.log1p(len(q)),risk_in,
                base*UNIT/1000/side**2,side/100.,cost(k)/5.]
        # Saturating normalization keeps large, unfamiliar fanouts finite.
        rows.append([min(z,12.)/3 for z in fields]+[float(k==label) for label in CLASSES])
    return np.array(rows,'f'),base,prices


def observe(r,s,refs):
    net=s.walk(refs[r['policy']],True)[2]
    check(sha(verilog(net,r['seed'])[0])==r['input'],'program changed')
    x,rough,extra=features(net,r['side'])
    y=[]
    for (k,*pins,dst),(gate,f,new,lim,obs) in zip(net[2],r['probes'],strict=True):
        check(k==gate and obs is not None and abs(caps()[k][1]-lim)<.002,'correspondence')
        y.append([cost(new)-cost(k),math.log1p(obs),float(new!=k)])
    return dict(seed=r['seed'],kind=r['policy'],x=x,y=np.array(y,'f'),size=len(x),rough=rough,extra=extra,
                base=r['base'],placed=r['sized'],slack=r['slacks'][-1],source=r['root'])


def sha(b):return hashlib.sha256(b).hexdigest()


def read(path,data,stop,complete):
    book=[]
    h=hashlib.sha256()
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db, \
            sqlite3.connect(data.resolve().as_uri()+'?mode=ro',uri=True) as src:
        meta=json.loads(db.execute('select config from meta where id=0').fetchone()[0])
        check(meta['library']==LIB_HASH,'library identity')
        check(all(digest(HERE/k)==v for k,v in meta['code'].items()),'placement program')
        rows={(i,k):(revision,json.loads(zlib.decompress(b))) for i,k,revision,b in db.execute(
              'select seed,policy,stamp,payload from observations where seed<? order by seed,policy',(stop,))}
        attempted=0
        failures=[]
        for i,root,blob in src.execute("select seed,root,example from derived where seed<? and fold='train' order by seed",(stop,)):
            s,refs=restore(blob)
            for key in ('seed','goal'):
                if (i,key) not in rows:
                    if key=='goal' and s.walk(s.seed,True)[2]==s.walk(refs[key],True)[2]:continue
                    if complete:raise ValueError('placement collection incomplete')
                    continue
                revision,r=rows.pop((i,key))
                check(revision==sha(blob) and r['root']==root and r['seed']==i and r['policy']==key,
                      'wrong program')
                h.update(json.dumps(r,sort_keys=True).encode())
                attempted+=1
                if not r.get('cec'):
                    failures.append(dict(seed=i,kind=key,error=r.get('error'),codes=r.get('codes')))
                    continue
                book.append(observe(r,s,refs))
        check(not rows,'unexpected observations')
    def dev(b):return int(sha(b['source'].encode())[:6],16)%8==1
    return [v for v in book if not dev(v)],[v for v in book if dev(v)],dict(
           series=h.hexdigest(),collector=meta,attempted=attempted,failed=failures)


class Repair(nn.Module):
    def __init__(self,width=48):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(23+len(CLASSES),width),nn.SiLU(),
                            nn.Linear(width,width),nn.SiLU())
        self.context=nn.Sequential(nn.Linear(width*2,width),nn.SiLU(),
                                   nn.Linear(width,width),nn.SiLU())
        self.head=nn.Linear(width*2,3)
        self.ports=nn.Linear(width,1)

    def forward(self,x,segment,n):
        a=self.local(x)
        mean=sum_at(a,segment,len(n))/n[:,None]
        maximum=torch.full_like(mean,-torch.inf)
        maximum.scatter_reduce_(0,segment[:,None].expand_as(a),a,'amax',include_self=False)
        context=self.context(torch.cat((mean,maximum),dim=1))
        z=self.head(torch.cat((a,context[segment]),dim=1))
        change,load,risk=z.unbind(1)
        predicted=F.softplus(change)*risk.sigmoid()
        main=sum_at(predicted[:,None],segment,len(n))[:,0]
        return main+self.ports(context)[:,0]*n.sqrt(),predicted,load,risk


def batch(rows):
    x,y=[torch.from_numpy(np.concatenate([r[k] for r in rows])) for k in ('x','y')]
    size=torch.tensor([r['size'] for r in rows])
    segment=torch.repeat_interleave(torch.arange(len(size)),size)
    base,label=[torch.tensor([r[k] for r in rows],dtype=torch.float32) for k in ('rough','placed')]
    return x,y,segment,size,base,label


def loss(net,rows):
    x,y,segment,size,base,target=batch(rows)
    delta,drives,load,risk=net(x,segment,size)
    change=target-base
    # Total-cost error includes inserted buffers, regardless of whether
    # drivers can be associated by name with individual cells.
    err=(delta-change)/base
    total=F.smooth_l1_loss(err*30,torch.zeros_like(err))
    driver=F.smooth_l1_loss(drives,y[:,0])
    cap=F.smooth_l1_loss(load,y[:,1])
    prob=F.binary_cross_entropy_with_logits(risk,y[:,2])
    paired=[]
    last={}
    for j,r in enumerate(rows):
        if r['seed'] in last:
            i=last[r['seed']]
            paired.append(30.*((delta[i]-delta[j])-(change[i]-change[j]))/base[i])
        last[r['seed']]=j
    l=torch.stack(paired+[total*0.])
    return total+.55*driver+.3*cap+.3*prob+.7*F.smooth_l1_loss(l,torch.zeros_like(l))


@torch.inference_mode()
def evaluate(net,rows):
    net.eval()
    records=[]
    for j in range(0,len(rows),32):
        part=rows[j:j+32]
        x,y,segment,size,base,target=batch(part)
        delta,drives,load,risk=net(x,segment,size)
        for i,r in enumerate(part):
            records.append(dict(seed=r['seed'],policy=r['kind'],truth=r['placed'],
                     logical=r['base'],estimated=r['rough'],cap=r['rough']+r['extra'],
                     model=float(delta[i]+base[i])))
    paired=collections.defaultdict(list)
    for r in records:paired[r['seed']].append(r)
    summary={}
    for key in ['logical','estimated','cap','model','truth']:
        costs=[min(vals,key=lambda r:r[key])['truth'] for vals in paired.values() if len(vals)==2]
        summary[key]=dict(mae=sum(abs(r[key]/r['truth']-1.) for r in records)/len(records),
                    pairs=len(costs),total=sum(costs))
    return summary,records


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    tic=cpu()
    wall=time.monotonic()
    fit,dev,info=read(a.observations,a.parents,a.stop,not a.partial)
    check(fit and dev,'empty group')
    train=collections.defaultdict(list)
    for r in fit:train[r['seed']].append(r)
    config=dict(seed=a.seed,epochs=a.epochs,partial=a.partial,width=a.width,stop=a.stop,
                family='repair',inputs=info,fit=len(fit),dev=len(dev),probes=sum(v['size'] for v in fit),
                version={k:digest(HERE/k) for k in ['sizing.py','generative.py','fit.py','placement.py','hardware.py']})
    print('fit',len(fit),len(dev),config['probes'],flush=True)
    out=a.out
    out.mkdir(exist_ok=True,parents=True)
    path=out/'progress.pt'
    net=Repair(a.width)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0035,weight_decay=.015)
    settings={'config':json.dumps(config,sort_keys=True)}
    before=duration=0.
    history=[]
    best=None
    if path.exists():
        state=torch.load(path,map_location='cpu',weights_only=True)
        check(state['config']==config,'training set modified')
        optimizer.load_state_dict(state['optimizer'])
        net.load_state_dict(state['net'])
        history=state['history']
        best=state['best']
        before=state['cpu']
        duration=state['wall']
    else:save_file(net.state_dict(),out/'initial.safetensors',metadata=settings)
    for e in range(len(history),a.epochs):
        begin=cpu()
        net.train()
        order=np.random.default_rng(a.seed+e).permutation(sorted(train))
        losses=[]
        for g in optimizer.param_groups:g['lr']=.0035*(.1+.9*math.cos(math.pi*.5*e/a.epochs)**2)
        for j in range(0,len(order),12):
            items=[r for i in order[j:j+12] for r in train[i]]
            optimizer.zero_grad(set_to_none=True)
            err=loss(net,items)
            err.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            losses.append(err.item())
        summary,_=evaluate(net,dev)
        z=summary['model']
        score=z['mae']
        history.append(dict(epoch=e+1,loss=float(np.mean(losses)),metrics=summary,cpu=cpu()-begin))
        if best is None or score<best[0]:
            best=score,e+1
            save_file(net.state_dict(),out/'best.safetensors',metadata=settings)
        tmp=path.with_suffix('.partial')
        torch.save(dict(config=config,optimizer=optimizer.state_dict(),net=net.state_dict(),history=history,
                        best=best,cpu=before+cpu()-tic,wall=duration+time.monotonic()-wall),tmp)
        tmp.replace(path)
        if (e+1)%10==0:print(e+1,round(score,5),z['pairs'],z['total'],best,flush=True)
    save_file(net.state_dict(),out/'final.safetensors',metadata=settings)
    net.load_state_dict(load_file(out/'best.safetensors'))
    summary,observed=evaluate(net,dev)
    check(summary==history[best[1]-1]['metrics'],'failed export')
    report=dict(config=config,cpu=before+cpu()-tic,wall=duration+time.monotonic()-wall,
               peak_kib=resource.getrusage(0).ru_maxrss,params=sum(x.numel() for x in net.parameters()),
               best_epoch=best[1],history=history,summary=summary,observed=observed,gpu_seconds=0,
               weights={p.stem:digest(p) for p in out.glob('*.safetensors')})
    (out/'fit.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps(summary))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('observations','parents','out'):p.add_argument(k,type=Path)
    for k,v in dict(seed=643,epochs=65,width=48,stop=1200).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--partial',action='store_true')
    run(p.parse_args())
