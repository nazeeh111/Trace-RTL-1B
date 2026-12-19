"""Adapt the area charged to each kind of implementation node.

Use exactly one context from the *original*, reused across alternate programs.
The model predicts strictly positive multipliers over frozen graph clusters.
Their sum across vertices is the estimate used to guide signed DAG extraction.
"""
from basis import *
import itertools,os
from llama import Backbone
from collect import slim
from torch.nn import functional as F

class Rates(nn.Module):
    def __init__(self,mode,x,bins,rank=12,h=32):
        super().__init__()
        self.mode=mode
        for name,n in [('mu',x),('sd',x),('end',2048),('average',(2,2048)),('scale',(2,2048)),('origin',(2,5632))]:
            self.register_buffer(name,torch.zeros(n))
        self.bias=nn.Parameter(torch.zeros(bins))
        if mode in ('fixed','lora'):
            if mode=='lora':
                self.a=nn.Linear(5632,rank,bias=False)
                self.b=nn.Linear(rank,2048,bias=False)
                nn.init.zeros_(self.b.weight)
            self.readout=nn.Linear(2048,h//2)
        elif mode=='local':self.readout=nn.Linear(x,h)
        if mode!='static':
            self.output=nn.Linear(h,bins,bias=False)
            nn.init.zeros_(self.output.weight)

    def init(self,b,train):
        self.end.copy_(b['end'])
        self.mu.copy_(b['x'][train].mean(0))
        self.sd.copy_(b['x'][train].std(0).clamp_min(.01))
        q=norm(b['z'][train],self.end)
        self.average.copy_(q.mean(0));self.scale.copy_(q.std(0).clamp_min(.01))
        self.origin.copy_(b['u'][train].mean(0))

    def forward(self,x,z,u,intervene=''):
        scores=self.bias.expand(x.size(0),-1)
        if self.mode!='static' and intervene!='off':
            if self.mode=='local':w=self.readout(((x-self.mu)/self.sd).clamp(-4,4))
            else:
                if self.mode=='lora' and intervene!='remove':
                    # A rank-r correction of the final down projection with
                    # its associated training-mean bias correction.
                    z=z+self.b(self.a(u-self.origin))
                y=((norm(z,self.end)-self.average)/self.scale).clamp(-4,4)
                w=self.readout(F.dropout(y,.12,self.training)).flatten(1)
            v=F.dropout(F.layer_norm(w,(w.size(1),)).tanh(),.15,self.training)
            scores=scores+self.output(v)
        return torch.exp(.75*torch.tanh(scores))

class Priced:
    """Match Score.batch so the search is identical under all price controls."""
    def __init__(self,encoder,categories,policy,*,backbone=None,quant=False):
        self.scorer=Score(encoder,quant)
        bank,b=tensors(categories)
        cfg,w=tensors(policy)
        if cfg['kind']!='rates-v1' or cfg['control']['basis']!=bank['signature'] or bank['backbone']!=REV:
            raise ValueError('policy identity')
        if sha(Path(encoder).read_bytes())!=bank['encoder'] or sha(Path(categories).read_bytes())!=cfg['control']['centroids']:
            raise ValueError('encoder identity')
        if not 1<=bank['dim']<=1024 or not 1<=bank['bins']<=1024:raise ValueError('basis dimensions')
        self.categories=Categories(bank['bins'],bank['dim'])
        self.categories.load_state_dict(b)
        m=Rates(**cfg['config'])
        m.load_state_dict(w)
        self.net=quantize_model(m) if quant else m.eval()
        self.backbone=backbone
        self.rates=None
    @torch.inference_mode()
    def condition(self,pre,intervene=''):
        a,x,_=tokens(pre)
        if self.net.mode in ('fixed','lora') and intervene!='off':
            if self.backbone is None:raise ValueError('TinyLlama required')
            z,u=contexts(self.backbone,torch.from_numpy(a[None]))
            z,u=(torch.from_numpy(t[None]) for t in unpack(encode(z[0],u[0])))
        else:z=u=None
        self.rates=self.net(torch.from_numpy(x[None]),z,u,intervene)[0]
        return self
    @torch.inference_mode()
    def batch(self,graphs):
        if self.rates is None:raise ValueError('call condition with baseline')
        batches=join([describe(g) for g in graphs])
        state,prior=hidden(self.scorer.model,batches)
        _,delay,_=self.scorer.model(*batches)
        charge=prior*self.rates[self.categories(state)]
        return [(float(v.sum()),s,v.numpy()) for v,s in zip(charge.split([len(g.gates) for g in graphs]),delay.tolist())]
    def __call__(self,g):return self.batch([g])[0]

class Data:
    def __init__(self,b):
        self.b=b
        self.folds=[]
        self.groups=defaultdict(list)
        for i,j in enumerate(b['root'].tolist()):self.groups[j].append(i)
        for i in range(3):
            ix=b['fold'].eq(i)
            self.folds.append(torch.unique(b['root'][ix],sorted=True))
        if len(set.union(*(set(s.tolist()) for s in self.folds)))!=sum(map(len,self.folds)):
            raise ValueError('root leakage')
    def gather(self,roots):
        bucket=[];left=[];right=[];loc=[]
        for i,k in enumerate(roots.tolist()):
            group=self.groups[k]
            for j,h in itertools.combinations(range(len(group)),2):
                left.append(len(bucket)+j)
                right.append(len(bucket)+h)
            bucket.extend(group)
            loc.extend([i]*len(group))
        return [torch.tensor(z,dtype=torch.long) for z in (bucket,loc,left,right)]
    def call(self,model,roots,reg,mode=''):
        b=self.b
        idx,g,l,r=self.gather(roots)
        if not len(l):raise ValueError('pairs')
        ref=b['area'][idx]
        prior=b['prior'][idx]
        if model is None:factor=torch.ones_like(prior)
        else:
            source=roots.roll(1) if mode=='shuffle' else roots
            factor=model(*(b[k][source] for k in ('x','z','u')),mode)[g]
        prices=factor*prior
        pred=prices.sum(-1)
        err=(pred/ref).log()
        global_error=F.smooth_l1_loss(err*9,torch.zeros_like(err))
        pair_err=(err[l]-err[r])*18
        pair_loss=F.smooth_l1_loss(pair_err,torch.zeros_like(pair_err))
        # Hellinger distance between induced and observed node charge.
        truth=b['observed'][idx]
        charge=((prices.clamp_min(1e-6).sqrt()-truth.sqrt()).square().sum(1)/ref).mean()
        value=.8*global_error+1.8*pair_loss+reg*charge+.03*factor.log().square().mean()
        scores=(ref[l]/ref[r]-1).abs()>.015
        accuracy=((ref[l]-ref[r])*(pred[l]-pred[r])>0)[scores].float().mean()
        best=pred.new_full((len(roots),),torch.inf).scatter_reduce_(0,g,pred.detach(),reduce='amin')
        optimum=ref.new_full((len(roots),),torch.inf).scatter_reduce_(0,g,ref,reduce='amin')
        equal=(pred.detach()==best[g])
        regret=torch.zeros_like(best).index_add_(0,g,(ref/optimum[g]-1)*equal)/torch.bincount(g[equal])
        stats=[value,global_error,pair_loss,charge,(pred/ref-1).abs().mean(),accuracy,regret.mean()]
        return value,dict(zip(('loss','global','pair','charge','mape','accuracy','regret'),
                            [round(float(v.detach()),7) for v in stats]),pairs=int(scores.sum()),n=len(idx))
    @torch.no_grad()
    def test(self,model,reg):
        rows={'initial':self.call(None,self.folds[2],reg)[1]}
        m=model.eval()
        for mode in ['normal','shuffle','remove','off']:
            rows[mode]=self.call(m,self.folds[2],reg,mode)[1]
        rows['int8']=self.call(quantize_model(m),self.folds[2],reg)[1]
        return rows

def run(args):
    torch.set_num_threads(1)
    b=torch.load(args.input/'cache.pt',map_location='cpu',weights_only=True)
    data=Data(b)
    for mode in args.modes:
        for seed in args.seeds:
            d=args.out/f'{mode}-{seed}'
            d.mkdir(exist_ok=True,parents=True)
            torch.manual_seed(seed)
            cfg=dict(mode=mode,x=b['meta']['x'],bins=b['meta']['bins'],rank=args.rank,h=args.h)
            net=Rates(**cfg)
            net.init(b,data.folds[0])
            ctrl=dict(basis=b['meta']['signature'],centroids=sha((args.input/'categories.safetensors').read_bytes()),
                      epochs=args.epochs,seed=seed,batch=args.batch,lr=args.lr,charge=args.charge,code=sha(Path(__file__).read_bytes()))
            meta=dict(kind='rates-v1',config=cfg,control=ctrl,backbone=REV,
                      trainable=sum(v.numel() for v in net.parameters()))
            opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.04)
            best=math.inf;hist=[];prior=[0.,0.];epoch=0
            ckpt=d/'state.pt'
            if ckpt.exists():
                p=torch.load(ckpt,map_location='cpu',weights_only=True)
                if p['meta']!=meta:raise ValueError('incompatible update')
                opt.load_state_dict(p['opt']);net.load_state_dict(p['model'])
                epoch,best,hist,prior=(p[k] for k in ('epoch','best','hist','prior'))
                torch.set_rng_state(p['rng'])
            else:store(d/'initial.safetensors',net.state_dict(),dict(meta,epoch=0))
            tic=time.process_time();wall=time.monotonic()
            while epoch<min(args.epochs,args.until or args.epochs):
                net.train()
                fit=data.folds[0]
                order=torch.randperm(len(fit),generator=torch.Generator().manual_seed(seed*1000+epoch))
                for par in opt.param_groups:par['lr']=args.lr*(.1+.9*math.cos(math.pi*epoch/(2*args.epochs))**2)
                for group in fit[order].split(args.batch):
                    if len(group)<3:continue
                    opt.zero_grad(set_to_none=True)
                    loss,_=data.call(net,group,args.charge)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
                epoch+=1
                net.eval()
                with torch.no_grad():_,val=data.call(net,data.folds[1],args.charge)
                dt=[prior[0]+time.process_time()-tic,prior[1]+time.monotonic()-wall]
                hist.append(dict(epoch=epoch,validation=val,cpu=round(dt[0],4),wall=round(dt[1],4),
                                 rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
                if val['loss']<best:
                    best=val['loss']
                    store(d/'best.safetensors',net.state_dict(),dict(meta,epoch=epoch))
                if epoch%10==0 or epoch==args.epochs or epoch==args.until:
                    print(mode,seed,json.dumps(hist[-1]),flush=True)
                    tmp=d/'partial.pt'
                    torch.save(dict(meta=meta,model=net.state_dict(),opt=opt.state_dict(),epoch=epoch,
                                    hist=hist,best=best,prior=dt,rng=torch.get_rng_state()),tmp)
                    tmp.replace(ckpt)
            if epoch==args.epochs:
                info,w=tensors(d/'best.safetensors')
                net.load_state_dict(w)
                test=data.test(net,args.charge)
                print('mixed',mode,seed,info['epoch'],json.dumps(test),flush=True)
                (d/'results.json').write_text(json.dumps(dict(meta=info,training=hist,mixed=test),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('input','out'):p.add_argument(k,type=Path)
    p.add_argument('--modes',nargs='+',choices=['lora','static','fixed','local'],default=['lora','static','fixed','local'])
    p.add_argument('--seeds',nargs='+',type=int,default=[421])
    p.add_argument('--charge',type=float,default=1.8)
    p.add_argument('--lr',type=float,default=.0025)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--until',type=int)
    p.add_argument('--h',type=int,default=32)
    p.add_argument('--rank',type=int,default=12)
    run(p.parse_args())
