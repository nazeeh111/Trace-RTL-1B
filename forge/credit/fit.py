"""Paired synthesis loss with an auxiliary conserved cost target at each vertex."""
from pathlib import Path
import argparse,sys,zlib,time,sqlite3,json,resource,random,math,hashlib,itertools
from collections import Counter,defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from ledger import setup,Graph,ROOT,sha
from representation import Credit,describe,join
sys.path.append(str(ROOT/'recover'))
from package import store,read as tensors,quantize_model

def code():
    return sha((ROOT/'credit/representation.py').read_bytes()+(ROOT/'agent/graph.py').read_bytes())

class Score:
    def __init__(self,path,q8=False):
        meta,weights=tensors(path)
        if meta['kind']!='circuit-credit-v1' or meta['features']!=code():raise ValueError('model')
        cfg=meta['config']
        if not 4<=cfg['h']<=512 or not 0<=cfg['depth']<=12:raise ValueError('config')
        model=Credit(**cfg)
        model.load_state_dict(weights)
        self.model=quantize_model(model) if q8 else model.eval()
    @torch.inference_mode()
    def batch(self,graphs):
        items=[describe(g) for g in graphs]
        a,d,c=self.model(*join(items))
        return list(zip(a.tolist(),d.tolist(),[x.numpy() for x in c.split([len(g.gates) for g in graphs])]))
    def __call__(self,g):return self.batch([g])[0]

def pack(rows,joiner=join):
    idx=list(range(len(rows)))
    left,right=zip(*[(i,j) for i in idx for j in idx if j>i and rows[i][0]==rows[j][0]]) if len(set(r[0] for r in rows))<len(rows) else ([],[])
    seed,op,prices,area,delay,graph,dummy=zip(*rows)
    x=joiner(graph)
    return (x,torch.from_numpy(np.concatenate(prices)),torch.tensor(area),torch.tensor(delay),
            torch.tensor(left,dtype=torch.long),torch.tensor(right,dtype=torch.long),dummy,seed,op)

def dataset(path,stop,batch,physical=None,describe_graph=describe,joiner=join):
    db=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
    if db.execute('select code from info').fetchone()!=(setup(),):raise ValueError('wrong ledger')
    if db.execute('select max(seed) from roots').fetchone()[0]<stop-1:raise ValueError('incomplete ledger')
    stats=Counter()
    labels={}
    if physical:
        with sqlite3.connect(f'file:{physical}?mode=ro',uri=True) as p:
            exact='charge' in [v[1] for v in p.execute('pragma table_info(placed)')]
            query='select id,area,delay,'+('charge' if exact else 'null')+' from placed'
            labels={k:(a,d,c) for k,a,d,c in p.execute(query)}
            stats['placed_charges']=int(exact)
    sql="""select seed,kind,split,id,n,m,a,s,bits,credit from graphs join roots using(seed)
           where seed<? order by seed,id"""
    cache=defaultdict(list);maps=defaultdict(list)
    h=hashlib.sha256()
    for seed,kind,split,key,n,m,a,s,body,c in db.execute(sql,(stop,)).fetchall():
        if physical:
            if key not in labels:continue
            a0=a
            a,d,cost=labels[key];s=2-d
            if cost is not None:c=cost
        stats['total']+=1
        if a<=0 or s is None or s>=2:continue
        raw=zlib.decompress(body)
        g=Graph.load(raw,n,m)
        if sha(raw)!=key:raise ValueError('digest')
        if len(g.gates)<=g.n+1:continue
        y=np.frombuffer(zlib.decompress(c),np.float32)
        if physical and cost is None:y=y*(a/a0)
        if len(y)!=len(g.gates) or not np.isclose(y.sum(),a):raise ValueError('price mismatch')
        fold='mixed' if split=='validation' else 'dev' if (seed//10)%7==0 else 'fit'
        stats[fold]+=1;stats[fold+'_gates']+=g.score()[0]
        h.update((key+str(a)+str(s)).encode())
        if physical:h.update(c)
        if cache[fold] and seed!=cache[fold][-1][0] and len(cache[fold])>=batch:
            maps[fold].append(pack(cache.pop(fold),joiner))
        cache[fold].append((seed,kind,y,a,2.-s,describe_graph(g),g.score()))
    db.close()
    for fold,r in cache.items():
        if r:maps[fold].append(pack(r,joiner))
    if min(len(maps[fold]) for fold in ['fit','dev','mixed'])<1:raise ValueError('empty fold')
    return maps,dict(stats,manifest=h.hexdigest())

def objective(model,data,credit,trade):
    inputs,charge,a,d,i,j,_,_,_=data
    pred,delay,gate=model(*inputs)
    v=(pred.clamp_min(.001)/a).log()
    t=(delay/d).log()
    value=F.smooth_l1_loss(v*8,torch.zeros_like(v))
    timing=F.smooth_l1_loss(t*4,torch.zeros_like(t))
    local=(F.smooth_l1_loss(gate,charge,reduction='none',beta=.65)*inputs[4]).sum()/inputs[4].sum()
    if len(i):
        delta=(v[i]-v[j])*14
        gap=(t[i]-t[j])*2
        pairs=F.smooth_l1_loss(delta,torch.zeros_like(delta))+.3*F.smooth_l1_loss(gap,torch.zeros_like(gap))
    else:pairs=pred.new_tensor(0.)
    return value+.42*timing+credit*local+trade*pairs,(pred.detach(),delay.detach(),gate.detach())

def evaluate(model,batches,credit,trade):
    stats=Counter();loss=0
    def account(x,y,l,r):
        mask=(x[l]/x[r]-1).abs()>.015
        signs=(x[l]-x[r])*(y[l]-y[r])
        return int(mask.sum()),float(((signs>0).float()+.5*(signs==0).float())[mask].sum())
    model.eval()
    with torch.no_grad():
        for data in batches:
            obj,(p,s,y)=objective(model,data,credit,trade)
            inputs,charge,a,d,i,j,raw,seeds,ops=data
            base=torch.tensor([float(t[0]) for t in raw])
            stats['n']+=len(p);loss+=float(obj)*len(p)
            stats['area_mape']+=float((p/a-1).abs().sum())
            stats['delay_mae']+=float((s-d).abs().sum())
            stats['charge_mae']+=float((y-charge).abs().sum())
            stats['nodes']+=len(y)
            count,win=account(a,p,i,j)
            stats['decisive']+=count;stats['correct']+=win
            stats['node_correct']+=account(a,base,i,j)[1]
            for seed,groups in itertools.groupby(range(len(seeds)),key=lambda k:seeds[k]):
                ix=list(groups)
                if len(ix)<2:continue
                goal=float(a[ix].min())
                stats['roots']+=1
                for name,metric in [('model',p),('nodes',base)]:
                    key=min(ix,key=lambda k:float(metric[k]))
                    stats[name+'_regret']+=float(a[key])/goal-1
    return dict(loss=round(loss/stats['n'],6),n=stats['n'],area_mape=round(stats['area_mape']/stats['n'],6),
        delay_mae=round(stats['delay_mae']/stats['n'],6),charge_mae=round(stats['charge_mae']/stats['nodes'],5),
        decisive=stats['decisive'],accuracy=round(stats['correct']/max(1,stats['decisive']),5),
        nodes_accuracy=round(stats['node_correct']/max(1,stats['decisive']),5),
        mean_regret=round(stats['model_regret']/max(1,stats['roots']),6),
        nodes_regret=round(stats['nodes_regret']/max(1,stats['roots']),6))

def run(args,*,factory=Credit,signature=code,kind='circuit-credit-v1',encode=describe,joiner=join,reference=None):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    cpu=time.process_time();start=time.monotonic()
    batches,stats=dataset(args.input,args.stop,args.batch,args.physical,encode,joiner)
    print(stats,'data cpu',round(time.process_time()-cpu,3),flush=True)
    torch.manual_seed(args.seed)
    cfg=dict(h=args.width,depth=args.depth)
    net=factory(**cfg)
    config={k:getattr(args,k) for k in ['seed','batch','stop','epochs','lr','trade','credit']}
    key=stats['manifest']
    if args.init:
        base,w=tensors(args.init)
        if base['features']!=signature() or base['config']!=cfg:raise ValueError('base')
        net.load_state_dict(w)
        config['init']=sha(args.init.read_bytes())
    meta=dict(kind=kind,features=signature(),config=cfg,manifest=key,physical=bool(args.physical),
              control=config,parameters=sum(p.numel() for p in net.parameters()))
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,betas=(.9,.98),weight_decay=.015)
    state=args.out/'resume.pt'
    history=[];prior=[0.,0.];epoch=0;best=math.inf
    if state.exists():
        raw=torch.load(state,map_location='cpu',weights_only=True)
        if meta!=raw['meta']:raise ValueError('changed training inputs')
        net.load_state_dict(raw['weights']);opt.load_state_dict(raw['opt'])
        prior=raw['time'];epoch=raw['epoch'];best=raw['best'];history=raw['history']
        print('resume',epoch,flush=True)
    else:store(args.out/'initial.safetensors',net.state_dict(),dict(meta,epoch=0))
    while epoch<min(args.until or args.epochs,args.epochs):
        rate=args.lr*(.06+.94*math.cos(math.pi*epoch/(2*args.epochs))**2)
        for group in opt.param_groups:group['lr']=rate
        net.train()
        order=list(range(len(batches['fit'])))
        random.Random(args.seed*12345+epoch).shuffle(order)
        total=0
        for j in order:
            opt.zero_grad(set_to_none=True)
            loss,_=objective(net,batches['fit'][j],args.credit,args.trade)
            total+=float(loss.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        epoch+=1
        val=evaluate(net,batches['dev'],args.credit,args.trade)
        clock=[prior[0]+time.process_time()-cpu,prior[1]+time.monotonic()-start]
        rec=dict(epoch=epoch,cpu=round(clock[0],3),wall=round(clock[1],3),train=round(total/len(order),5),
                 dev=val,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        history.append(rec)
        if val['loss']<best:
            best=val['loss']
            store(args.out/'best.safetensors',net.state_dict(),dict(meta,epoch=epoch))
        print(json.dumps(rec),flush=True)
        tmp=state.with_suffix('.part')
        torch.save(dict(meta=meta,weights=net.state_dict(),opt=opt.state_dict(),epoch=epoch,history=history,best=best,time=clock),tmp)
        tmp.replace(state)
    if epoch==args.epochs:
        store(args.out/'last.safetensors',net.state_dict(),dict(meta,epoch=epoch))
        meta_best,w=tensors(args.out/'best.safetensors')
        net.load_state_dict(w)
        scores={k:evaluate(m,batches['mixed'],args.credit,args.trade) for k,m in [('float',net),('int8',quantize_model(net))]}
        if reference is not None:scores['analytic']=evaluate(reference,batches['mixed'],args.credit,args.trade)
        print('mixed',scores,flush=True)
        (args.out/'results.json').write_text(json.dumps(dict(meta=meta_best,stats=stats,history=history,mixed=scores),indent=2)+'\n')

def parser():
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--physical',type=Path)
    p.add_argument('--init',type=Path)
    for k,v in [('stop',600),('epochs',16),('batch',40),('seed',313),('depth',2),('width',32),('until',0)]:
        p.add_argument('--'+k,type=int,default=v)
    for k,v in [('lr',.003),('trade',1.),('credit',.9)]:p.add_argument('--'+k,type=float,default=v)
    return p

if __name__=='__main__':
    run(parser().parse_args())
