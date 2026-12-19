"""Condition the next Boolean instruction on the current circuit through TinyLlama.

An actual low-rank update to layer 21's down projection conditions an entire
pair-scoring decoder. A cached forward pass through the frozen prefix is
sufficient during adaptation. New circuits require the backbone at inference.
"""
from pathlib import Path
from collections import Counter
import os,sys,time,json,resource,argparse,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from align import ROOT,N,B,read_db,sha
sys.path.append(str(ROOT/'backbone'))
from adapt import unpack_data,read,norm
from network import Builder
from stream import features

def labels(items,key):
    ids=np.zeros((len(items),N*N*5),np.float32)
    for j,r in enumerate(items):
        vals=r[key][3]
        ids[j,vals]=1/len(vals)
    return torch.from_numpy(ids)

def embed(net,x):
    e=F.silu(net.input(x*net.scale))
    for module in net.blocks:e=module(e)
    return net.out[:2](e)

@torch.inference_mode()
def hidden(net,rows):
    result=[]
    for k in range(0,len(rows),192):
        data=np.reshape(np.frombuffer(b''.join(t[0] for t in rows[k:k+192]),dtype='<u8'),(-1,N+1,B//64))
        y=data[:,-1]
        feat=features(data[:,:N],y,np.full_like(y,-1,dtype=np.int64).view(np.uint64),net.input.in_features)
        result.append(embed(net,torch.from_numpy(feat)).half())
    return torch.cat(result,0)
def dataset(args):
    data,base,vals,keys,splits,digests=unpack_data(args.context,args.stop)
    ids={s:i for i,s in enumerate(digests)}
    rows=read_db(args.pairs,'select data,info from samples where seed<? order by seed,id',args.stop)
    meta=[json.loads(s[1]) for s in rows]
    ix=torch.tensor([ids[r['src']] for r in meta],dtype=torch.long)
    if any(keys[i]!=r['seed'] or splits[i]!=r['split'] for i,r in zip(ix.tolist(),meta)):raise ValueError('cross-root alignment')
    count=Counter(r['seed'] for r in meta)
    weight=torch.tensor([1/math.sqrt(count[r['seed']]) for r in meta])
    weight/=weight.mean()
    discount=torch.tensor([min(1.,max(.2,r['gain']*8)) for r in meta])
    source,better=labels(meta,'source'),labels(meta,'better')
    if args.local:
        from localcost import canonical,identity
        costs={key:(a,t) for key,a,t in read_db(args.local,'select id,area,slack from costs')}
        signs=[]
        for row in meta:
            (a,x),(b,y)=[costs[identity(canonical(row[k]))] for k in ['source','better']]
            # Only prefer a cut saving area without incurring more than 20ps
            # extra delay on this proxy, with both paths meeting the budget.
            if min(x,y)<0 or a==b or (a-b)*(x-y)>0 and abs(x-y)>.02:signs.append(0.)
            else:signs.append((a-b)/max(a,b))
        strength=torch.tensor(signs)
        pa,pb=source,better
        flip=strength[:,None]<0
        unknown=strength[:,None]==0
        middle=(pa+pb)*.5
        source=torch.where(unknown,middle,torch.where(flip,pb,pa))
        better=torch.where(unknown,middle,torch.where(flip,pa,pb))
        discount=(strength.abs()*6).clamp(max=1)
    fit=(splits=='train')&((keys//10)%7!=0)
    val=(splits=='train')&~fit
    mixed=splits=='validation'
    subsets={k:torch.from_numpy(np.flatnonzero(mask[ix.numpy()])) for k,mask in [('fit',fit),('val',val),('mixed',mixed)]}
    if min(v.numel() for v in subsets.values())<1:raise ValueError('empty partition')
    initial=torch.load(args.initial,map_location='cpu',weights_only=True)
    net=Builder(**initial['config'])
    net.load_state_dict(initial['weights']);net.eval()
    h=hidden(net,rows)
    # Only fitting contexts can affect feature normalizers.
    x=data[0]
    mu=x[fit].mean(0)
    sd=x[fit].std(0).clamp_min(.02)
    digest=sha(''.join(r['identity']+r['src']+r['dst'] for r in meta).encode())
    if args.local:
        digest=sha(digest.encode()+strength.numpy().tobytes())
    return net,data,ix,h,source,better,weight,discount,subsets,mu,sd,digest

class Adapter(nn.Module):
    def __init__(self,mode,head,mean,sd,end,rank=12,width=24):
        super().__init__()
        self.mode=mode
        self.h=head.in_features
        self.register_buffer('base_w',head.weight.detach().clone())
        self.register_buffer('base_b',head.bias.detach().clone())
        self.register_buffer('mean',mean)
        self.register_buffer('sd',sd)
        self.register_buffer('end',end)
        self.delta=nn.Parameter(torch.zeros(5,self.h+1))
        if mode in ('fixed','lora','graph','source_lora'):
            if mode=='graph':self.compress=nn.Linear(mean.numel(),width*2)
            else:self.compress=nn.Linear(2048,width)
            self.expand=nn.Linear(width*2,5*(self.h+1),bias=False)
            nn.init.zeros_(self.expand.weight)
        if mode in ('lora','source_lora'):
            self.a=nn.Linear(5632,rank,bias=False)
            self.b=nn.Linear(rank,2048,bias=False)
            nn.init.zeros_(self.b.weight)

    def condition(self,x,z,u,remove=False,disable=False):
        n=x.shape[0]
        params=self.delta.expand(n,-1,-1)
        if not disable and self.mode in ('fixed','lora','graph','source_lora'):
            if self.mode=='graph':
                q=self.compress(((x-self.mean)/self.sd).clamp(-6,6))
            else:
                if self.mode in ('lora','source_lora') and not remove:
                    z=z+self.b(self.a(u))
                v=F.layer_norm(norm(z,self.end),(2048,))
                q=self.compress(F.dropout(v,.08,self.training)).flatten(1)
            change=self.expand(F.dropout(torch.tanh(q),.08,self.training)).view(n,5,self.h+1)
            params=params+change*.12
        return self.base_w+params[:,:,:-1],self.base_b+params[:,:,-1]

    def forward(self,h,x,z,u,idx,remove=False,disable=False):
        weights,bias=self.condition(x,z,u,remove,disable)
        n=len(h)
        flat=h.float().reshape(n,N*N,self.h)
        scores=torch.bmm(flat,weights.index_select(0,idx).transpose(-1,-2))+bias.index_select(0,idx)[:,None]
        vals=scores.view(n,N,N,5)
        z=(vals+vals.transpose(1,2)[:,:,:,[0,2,1,3,4]])*.5
        return z.masked_fill(torch.ones(N,N,dtype=torch.bool).tril()[None,:,:,None],-1e4).flatten(1)

def masks(a,b):
    # Compare only the *differing* legal instructions, avoiding ambiguous
    # negative labels where a cheap and an expensive implementation agree.
    src=(a>0)&(b==0)
    dst=(a==0)&(b>0)
    return src,dst,src.any(-1)&dst.any(-1)

def difference(z,src,dst):
    def lse(m):return z.masked_fill(~m,-1e4).logsumexp(-1)
    return lse(dst)-lse(src)

def utility(mode,z,a,b,w,g):
    label=a if mode in ('source','source_lora') else b
    if mode=='neutral':label=(a+b)*.5
    loss=F.cross_entropy(z,label,reduction='none')
    if mode not in ('source','target','source_lora','neutral'):
        left,right,valid=masks(a,b)
        margin=difference(z,left,right)
        loss=loss+g*valid*.25*F.softplus(.35-margin)
    return (w*loss).sum()/w.sum()

def atomic(path,obj):
    tmp=path.with_suffix(path.suffix+'.partial')
    torch.save(obj,tmp);os.replace(tmp,path)
def train(args):
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(args.threads)
    start=time.monotonic();cpu=time.process_time()
    net,data,ix,h,a,b,weights,gain,sets,mu,sd,digest=dataset(args)
    print('alignment',digest,'shape',list(h.shape),'subsets',{k:len(v) for k,v in sets.items()},'cpu',time.process_time()-cpu,flush=True)
    end=read(args.folder)
    base_sha=sha(args.initial.read_bytes())
    for seed in args.seeds:
      for mode in args.modes:
        torch.manual_seed(seed)
        cfg=dict(mode=mode,rank=args.rank,width=args.width)
        control=dict(seed=seed,stop=args.stop,initial=base_sha,pairs=digest,config=cfg,epochs=args.epochs,batch=args.batch,lr=args.lr)
        if args.local:control['local_proxy']=True
        if args.anchor:control['anchor']=args.anchor
        adapter=Adapter(head=net.out[-1],mean=mu,sd=sd,end=end,**cfg)
        optimizer=torch.optim.AdamW(adapter.parameters(),lr=args.lr,betas=(.9,.98),weight_decay=.04)
        path=args.out/f'{mode}-{seed}.pt'
        resume=path.with_suffix('.state')
        def forward(select,**kw):
            refs,indices=torch.unique(ix[select],return_inverse=True)
            ctx=[x.index_select(0,refs) for x in data]
            return adapter(h.index_select(0,select),*ctx,indices,**kw)
        @torch.no_grad()
        def evaluate(select,**kw):
            adapter.eval()
            logits=torch.cat([forward(piece,**kw) for piece in select.split(args.batch)])
            src=a[select];dst=b[select]
            left,right,valid=masks(src,dst)
            delta=difference(logits,left,right)
            def rate(label):
                hits=label.gather(1,logits.topk(5,-1).indices)>0
                return [round(float(x),6) for x in [hits[:,0].float().mean(),hits.any(-1).float().mean(),F.cross_entropy(logits,label)]]
            return dict(n=len(select),target=rate(dst),source=rate(src),preferences=int(valid.sum()),
                        preference=float((delta[valid]>0).float().mean()) if valid.any() else None)
        before=time.process_time();tic=time.monotonic()
        epoch=0;old_cpu=old_wall=0.
        history=[]
        best=math.inf
        baseline=evaluate(sets['mixed'])
        if args.anchor:
            with torch.no_grad():
                prior=torch.cat([forward(piece,disable=True).softmax(1) for piece in torch.arange(len(h)).split(args.batch)])
        if resume.is_file():
            r=torch.load(resume,map_location='cpu',weights_only=True)
            if r['control']!=control:raise ValueError('mismatched checkpoint')
            adapter.load_state_dict(r['state']);optimizer.load_state_dict(r['optimizer'])
            torch.set_rng_state(r['rng'])
            epoch,old_cpu,old_wall,history,best=[r[k] for k in ('epoch','cpu','wall','history','best')]
        while epoch<args.epochs:
            adapter.train()
            lr=args.lr*(.12+.88*math.cos(math.pi*epoch/(2*args.epochs))**2)
            for group in optimizer.param_groups:group['lr']=lr
            losses=[]
            order=np.random.default_rng(seed*10000+epoch).permutation(len(sets['fit']))
            for select in sets['fit'][order].split(args.batch):
                optimizer.zero_grad(set_to_none=True)
                z=forward(select)
                loss=utility(mode,z,a[select],b[select],weights[select],gain[select])
                if args.anchor:
                    loss=loss+args.anchor*F.kl_div(z.log_softmax(1),prior[select],reduction='batchmean')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.)
                optimizer.step()
                losses.append(float(loss.detach()))
            epoch+=1
            val=evaluate(sets['val'])
            # No held-out metric enters checkpoint selection.
            score=val['target'][2] if mode not in ('source','source_lora') else val['source'][2]
            if mode=='neutral':score=(val['source'][2]+val['target'][2])*.5
            if score<best:
                best=score
                atomic(path,dict(control=control,state=adapter.state_dict(),epoch=epoch))
            row=dict(epoch=epoch,val=val,loss=float(np.mean(losses)))
            history.append(row)
            if epoch%5==0 or epoch==args.epochs:
                c=old_cpu+time.process_time()-before
                w=old_wall+time.monotonic()-tic
                atomic(resume,dict(control=control,state=adapter.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,
                                   rng=torch.get_rng_state(),history=history,best=best,cpu=c,wall=w))
                print(mode,seed,epoch,'val',val['target'],val['preference'],'cpu',round(c,3),flush=True)
        saved=torch.load(path,map_location='cpu',weights_only=True)
        adapter.load_state_dict(saved['state'])
        result=dict(control=control,n=sum(p.numel() for p in adapter.parameters()),history=history,selected=saved['epoch'],
                    evaluation={k:evaluate(v) for k,v in sets.items()},unchanged=baseline,
                    remove_lora=evaluate(sets['mixed'],remove=True),remove_context=evaluate(sets['mixed'],disable=True),
                    cpu=old_cpu+time.process_time()-before,wall=old_wall+time.monotonic()-tic,
                    rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        path.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
        print(mode,seed,'mixed',json.dumps(result['evaluation']['mixed']),flush=True)
    print('total',time.process_time()-cpu,time.monotonic()-start,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('pairs','context','folder','initial','out'):p.add_argument(name,type=Path)
    for name,val in dict(rank=12,width=24,stop=300,threads=1,batch=128,epochs=25).items():p.add_argument('--'+name,default=val,type=int)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--seeds',type=int,nargs='+',default=[313])
    p.add_argument('--modes',choices=['lora','source','target','pair','fixed','graph','source_lora','neutral'],nargs='+',
                   default=['lora','source','target','pair','fixed','graph','source_lora'])
    p.add_argument('--local',type=Path)
    p.add_argument('--anchor',type=float,default=0.)
    train(p.parse_args())
