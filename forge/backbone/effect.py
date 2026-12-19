"""Graph-conditioned low-rank adaptation with physical cell composition supervision."""
import argparse,json,math,os,sqlite3,time,resource,zlib
from pathlib import Path
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from adapt import read,unpack_data,targets,estimates,priors,indices,metrics,objective
from cache import sha,norm
from structure import nodes,supervised,gather
from collect import areas

class Exchange(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.lift=nn.Linear(h,2*h,bias=False)
        self.mix=nn.Linear(h*4,h)
        self.select=nn.Linear(h,h)
    def forward(self,v,meta,edges):
        f,b=self.lift(v).chunk(2,-1)
        zero=v.new_zeros((1,v.size(1)))
        f=torch.cat([zero,f])
        i,j=edges
        up=f.index_select(0,meta[:,0])+f.index_select(0,meta[:,1])
        ctrl=f.index_select(0,meta[:,2])
        down=torch.zeros_like(f)
        down.index_add_(0,i,b.index_select(0,j-1))
        down=down[1:]/meta[:,3:4].clamp_min(1)
        w=self.mix(torch.cat([v,up,down,ctrl],-1))
        return v+F.silu(w)*self.select(v).sigmoid()

def aggregate(v,index,n):
    return v.new_zeros((n,v.shape[1])).index_add_(0,index,v)

class Effect(nn.Module):
    def __init__(self,mode,mean,scale,end,hidden=32,layers=2,rank=12):
        super().__init__()
        self.mode=mode
        self.register_buffer('mean',mean)
        self.register_buffer('scale',scale)
        self.register_buffer('end',end)
        self.inp=nn.Linear(36,hidden)
        self.exchange=nn.ModuleList([Exchange(hidden) for _ in range(layers)])
        self.global_stats=nn.Sequential(nn.Linear(mean.numel(),hidden),nn.SiLU(),nn.Dropout(.1))
        self.fuse=nn.Sequential(nn.Linear(hidden*3,2*hidden),nn.SiLU(),nn.Dropout(.1),nn.Linear(2*hidden,2*hidden))
        self.output=nn.Linear(2*hidden,2)
        self.bom=nn.Linear(2*hidden,8)
        if mode in ('fixed','adapt'):
            self.q=nn.Linear(2048,hidden,bias=False)
        if mode=='adapt':
            self.a=nn.Linear(5632,rank,bias=False)
            self.b=nn.Linear(rank,2048,bias=False)
            nn.init.zeros_(self.b.weight)

    def forward(self,graphs,x,z,u,uncouple=False):
        feats,meta,edges,index,size=graphs
        h=self.inp.out_features
        v=F.silu(self.inp(feats))
        for layer in self.exchange:v=layer(v,meta,edges)
        avg=aggregate(v,index,len(x))/size[:,None]
        critical=(feats[:,26]+.1).unsqueeze(1)
        path=aggregate(v*critical,index,len(x))/aggregate(critical,index,len(x))
        local=self.global_stats(((x-self.mean)/self.scale).clamp(-5,5))
        state=self.fuse(torch.cat([local,avg,path],-1))
        if self.mode!='graph':
            if self.mode=='adapt' and not uncouple:
                z=z+self.b(self.a(u))
            latent=self.q(F.dropout(norm(z,self.end),.12,self.training))
            cues=torch.tanh(latent*.15).flatten(1)
            state=state*(1+.25*cues)+.25*cues
        return self.output(state),self.bom(state)

def load_graphs(labels,hashes,stop):
    db=sqlite3.connect(f'file:{labels}?mode=ro',uri=True)
    items=db.execute('select record from cases where seed<? order by seed',(stop,)).fetchall()
    db.close()
    keys=set(hashes)
    count=0
    table={}
    cost=areas()
    for row in items:
        group=json.loads(zlib.decompress(row[0]))
        for record in group['scores']:
            digest=record['digest']
            if digest not in keys:continue
            a=supervised(record['post'],cost)
            if abs(float(a.sum())-record['area'])>.002*record['area']:raise ValueError('inconsistent cell sums')
            table[digest]=nodes(record['pre']),a/record['area']
    if len(table)!=len(keys):raise ValueError('missing graph')
    return [table[k][0] for k in hashes],torch.from_numpy(np.stack([table[k][1] for k in hashes]))

def minibatches(groups,size,order=None):
    ids=np.arange(len(groups)) if order is None else order
    for k in range(0,len(ids),size):yield torch.cat([groups[j] for j in ids[k:k+size]])

def train(args):
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    start=time.monotonic();proc=time.process_time()
    data,base,vals,groups,split,hashes=unpack_data(args.context,args.stop)
    x,z,u=data
    graphs,fractions=load_graphs(args.labels,hashes,args.stop)
    active=(split=='train')&((groups//10)%7!=0)
    sets={'train':indices(groups,active),'inner':indices(groups,(split=='train')&~active),'mixed':indices(groups,split=='validation')}
    mask=vals>0
    true=targets(vals,base)
    mu=x[active].mean(0)
    sd=x[active].std(0).clamp_min(.02)
    end=read(args.folder)
    count=sum(len(t[0]) for t in graphs)
    ids=torch.as_tensor(groups)
    digest=sha(''.join(hashes).encode())
    print(json.dumps(dict(graphs=len(graphs),nodes=count,groups={k:len(s) for k,s in sets.items()},
                          data_cpu=time.process_time()-proc,digest=digest)),flush=True)
    for seed in args.seeds:
      for mode in args.modes:
        torch.manual_seed(seed)
        cfg=dict(mode=mode,hidden=args.hidden,layers=args.layers,rank=args.rank)
        m=Effect(mean=mu,scale=sd,end=end,**cfg)
        np_=sum(q.numel() for q in m.parameters())
        optim=torch.optim.AdamW(m.parameters(),lr=args.lr,betas=(.9,.98),weight_decay=.025)
        path=args.out/f'{mode}-{seed}.pt'
        recovery=path.with_suffix('.state')
        control=dict(cfg=cfg,seed=seed,digest=digest,stop=args.stop,batch=args.batch,
                     lr=args.lr,epochs=args.epochs,relative=not args.absolute,composition=args.composition)
        @torch.inference_mode()
        def evaluate(sets,uncouple=False):
            m.eval()
            predictions=torch.zeros_like(vals)
            for group in sets.values():
                for ix in minibatches(group,args.batch):
                    pred,_=m(gather(graphs,ix.tolist()),x[ix],z[ix],u[ix],uncouple)
                    predictions[ix]=estimates(pred,base[ix])
            return {k:metrics(vals,predictions,s) for k,s in sets.items()}
        def checkpoint(file,obj):
            tmp=file.with_suffix('.partial')
            torch.save(obj,tmp)
            os.replace(tmp,file)
        epoch=0;best=1e9;history=[];elapsed=0.;clock=0.
        if recovery.exists():
            r=torch.load(recovery,weights_only=True,map_location='cpu')
            if r['control']!=control:raise ValueError('changed training control')
            m.load_state_dict(r['state']);optim.load_state_dict(r['optimizer'])
            torch.set_rng_state(r['rng'])
            epoch=r['epoch'];best=r['best'];history=r['history']
            elapsed=r['cpu'];clock=r['wall']
        else:
            checkpoint(path.with_suffix('.initial'),dict(control=control,state=m.state_dict(),epoch=0))
        before=time.process_time();wall=time.monotonic()
        while epoch<args.epochs:
            m.train()
            losses=[]
            order=np.random.default_rng(seed*10_000+epoch).permutation(len(sets['train']))
            lr=args.lr*(.15+.85*math.cos(math.pi*epoch/(2*args.epochs))**2)
            for group in optim.param_groups:group['lr']=lr
            for ix in minibatches(sets['train'],args.batch,order):
                optim.zero_grad(set_to_none=True)
                pred,comp=m(gather(graphs,ix.tolist()),x[ix],z[ix],u[ix])
                loss=objective(pred,true[ix],ids[ix],mask[ix],not args.absolute)
                loss=loss+args.composition*F.cross_entropy(comp,fractions[ix])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
                optim.step()
                losses.append(float(loss.detach()))
            epoch+=1
            val=evaluate({'inner':sets['inner']})['inner']
            selection=val['regret']+.2*val['mae_area']+.1*(val['mae_delay'] or 0)
            if selection<best:
                best=selection
                checkpoint(path,dict(control=control,state=m.state_dict(),epoch=epoch))
            row=dict(epoch=epoch,loss=float(np.mean(losses)),**val)
            history.append(row)
            if epoch%4==0 or epoch==args.epochs:
                c=elapsed+time.process_time()-before
                w=clock+time.monotonic()-wall
                checkpoint(recovery,dict(control=control,state=m.state_dict(),epoch=epoch,history=history,best=best,
                                         rng=torch.get_rng_state(),optimizer=optim.state_dict(),cpu=c,wall=w))
                print(mode,seed,epoch,'inner',round(val['pair_acc'],4),round(val['regret'],4),'cpu',round(c,2),flush=True)
        saved=torch.load(path,map_location='cpu',weights_only=True)
        m.load_state_dict(saved['state'])
        final=evaluate(sets)
        off=evaluate({'mixed':sets['mixed']},True) if mode=='adapt' else None
        record=dict(control=control,params=np_,selected=saved['epoch'],history=history,evaluation=final,
                    remove_update=off,proxy=metrics(vals,priors(base),sets['mixed']),
                    cpu=elapsed+time.process_time()-before,wall=clock+time.monotonic()-wall,
                    peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        path.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
        print(mode,seed,'test',json.dumps(final['mixed']),flush=True)
    print('total',dict(cpu=time.process_time()-proc,wall=time.monotonic()-start),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['labels','context','folder','out']:p.add_argument(k,type=Path)
    for k,n in dict(stop=200,hidden=32,rank=12,layers=2,batch=12,threads=1,epochs=32).items():p.add_argument('--'+k,type=int,default=n)
    p.add_argument('--seeds',type=int,nargs='+',default=[317])
    p.add_argument('--modes',nargs='+',choices=['adapt','graph','fixed'],default=['adapt','graph','fixed'])
    p.add_argument('--absolute',action='store_true')
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--composition',type=float,default=.45)
    train(p.parse_args())
