"""Learn per-instance cell-area residuals and evaluate changes within one function.

The only labels enter in fitting mode. No development implementation is
opened by this module. All policies see the same graph, pin classes, phase
estimates and assignments. The treatment is which scalar area labels are
given to training. A separate diagnostic removes formal flip responses.
"""
import closed_quotient as q
from closed_quotient import (Path,sha,raw,check,plan,freeze,cpu,resource,argparse,json,
                            np,math,os,S,T,K,D)
import closed_tree as tree
from learn import bytes_model,torch,export
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from safetensors import safe_open
import time


SEEDS=(10861,17239,34511)
MODES=('decoded','local','permuted','blind','bag','linear','aig','point')
KIND='lane-potential-1'
MAXTREE=13


def code():
    return sha(Path(__file__).read_bytes()+q.code().encode())


def sealed(path,b):
    if path.exists():check(path.read_bytes()==b,'sealed file changed')
    else:
        tmp=path.with_suffix('.new')
        tmp.write_bytes(b)
        tmp.replace(path)


class Cases:
    """Map each reached state to its measured graph without ordering by price."""
    def __init__(self,input_dir,features,fold):
        self.rows,self.plan=plan(input_dir,fold)
        self.fold=fold
        self.folder=input_dir
        buf=(features/(fold+'.json')).read_bytes()
        self.source=sha(buf)
        meta=json.loads(buf)
        check(meta['plan']==self.plan and meta['code']==q.code() and
              len(meta['files'])*32==len(self.rows),'feature source')
        sizes=[]
        parts=[]
        for k,(file,h) in enumerate(sorted(meta['files'].items())):
            path=features/file
            check(path.name==f'{fold}-{32*k:04d}.npz' and sha(path.read_bytes())==h,'fragment')
            arrays,header=q.read_chunk(path)
            check(header['index']==32*k and header['plan']==self.plan,'fragment order')
            parts.append(arrays)
            sizes.extend(np.diff(arrays['offsets']).tolist())
        n,p,m=len(sizes),len(self.rows),max(sizes)
        check(0<m<=128 and n==meta['counts']['unique'],'batch shape')
        self.sizes=torch.tensor(sizes)
        x=np.zeros((n,m,D),dtype=np.float16)
        edge=np.zeros((n,m,m),dtype=np.int8)
        self.address=np.full((p,MAXTREE),-1,np.int64)
        self.static=np.zeros((p,MAXTREE,5),np.float32)
        base=0
        for j,t in enumerate(parts):
            cursor=0
            for h,(a,b) in enumerate(zip(t['offsets'][:-1],t['offsets'][1:],strict=True)):
                tsize=int(b-a)
                x[base+h,:tsize]=t['features'][a:b]
                e=t['edges'][cursor:cursor+tsize*tsize].reshape(tsize,tsize)
                edge[base+h,:tsize,:tsize]=e
                cursor+=tsize*tsize
            check(cursor==len(t['edges']),'edge offsets')
            for row,cell,node in t['address'].tolist():
                i=32*j+row
                check(0<=cell<len(self.rows[i]['cells']) and self.address[i,cell]<0 and
                      0<=node<len(t['bills']),'node assignment')
                self.address[i,cell]=base+node
                self.static[i,cell]=t['bills'][node]
            base+=len(t['bills'])
        self.address=torch.from_numpy(self.address)
        self.static=torch.from_numpy(self.static)
        self.live=self.address>=0
        self.x=torch.from_numpy(x)
        self.edge=torch.from_numpy(edge)
        check(base==n and self.live.sum().item()==sum(len(r['cells']) for r in self.rows)
              and all(self.live[j,:len(r['cells'])].all() for j,r in enumerate(self.rows)),
              'candidate coverage')

    def targets(self,scope,seed):
        check(self.fold=='fit' and scope in MODES,'no prediction-time measurements')
        records,h=tree.costs(self.folder,'fit',self.plan,'local' if scope=='local' else 'decoded')
        out=torch.zeros_like(self.live,dtype=torch.float32)
        rng=np.random.default_rng(seed+37913)
        for j,(prices,row) in enumerate(zip(records,self.rows,strict=True)):
            check(len(prices)==len(row['cells']),'joint labels')
            base=prices[0][0]
            check(base>=0 and prices[0][1]>=0,'ineligible start')
            vals=[b if delay>=0 else base*1.25+1. for b,delay,_ in prices]
            if scope=='permuted':vals=[vals[0],*rng.permutation(vals[1:]).tolist()]
            out[j,:len(vals)]=torch.tensor(vals)
        return out,h

    def batch(self,idx):
        live=self.live[idx]
        address=self.address[idx][live]
        m=int(self.sizes[address].max())
        x=self.x[address,:m].float()
        edge=self.edge[address,:m,:m].float()
        static=self.static[idx][live]
        return (x,edge,static),live


class Context(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.fuse=nn.Linear(width*5,width)
        self.gate=nn.Linear(width,width)
        self.norm=nn.LayerNorm(width)

    def forward(self,x,adj,valid):
        n,b,w=x.shape
        msg=(adj@x).view(n,4,b,w).transpose(1,2).flatten(2)
        y=F.silu(self.fuse(torch.cat([x,msg],-1)))
        return self.norm(x+self.gate(y))*valid


class Potential(nn.Module):
    def __init__(self,mode,width=32,layers=2):
        super().__init__()
        check(mode in MODES and 8<=width<=128 and 1<=layers<=4,'network')
        self.spec=dict(mode=mode,width=width,layers=layers)
        self.mode=mode
        if mode=='linear':self.read=nn.Linear(D,1)
        else:
            self.embed=nn.Sequential(nn.Linear(D,width),nn.LayerNorm(width),nn.SiLU())
            self.layers=nn.ModuleList(Context(width) for _ in range(0 if mode=='bag' else layers))
            self.read=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))

    def forward(self,x,edge,static):
        valid=x[:,:,:1]
        density=x[:,:,1]*4.
        if self.mode=='blind':
            x=x.clone()
            x[:,:,S:S+T]=0.
        if self.mode=='aig':
            x=x.clone()
            x[:,:,S+T:]=0.
            anchor=static[:,3]*.798
        else:anchor=static[:,0]*.266
        state=x
        if self.mode!='linear':
            state=self.embed(x)*valid
            use=edge.abs()
            direct=use.sum(-1,keepdim=True).clamp_min(1.)
            rev=use.sum(1,keepdim=True).transpose(1,2).clamp_min(1.)
            adj=torch.cat([use/direct,edge/direct,use.transpose(1,2)/rev,
                           edge.transpose(1,2)/rev],1)
            for layer in self.layers:state=layer(state,adj,valid)
        # Learn an additive correction per physical instance. Sharing is
        # represented by the quotient, so a global decoder pin costs once.
        change=self.read(state).squeeze(-1)
        return anchor+.266*(change*density*valid.squeeze(-1)).sum(1)


def objective(pred,labels,live,mode):
    n=live.float().sum(1).clamp_min(1)
    def avg(u):return (u*live).sum(1)/n
    scale=(.06*labels[:,:1]).clamp_min(1.)
    residual=(pred-labels)/scale
    absolute=avg(F.smooth_l1_loss(residual,torch.zeros_like(residual),reduction='none'))
    if mode=='point':return absolute.mean()
    # Paired contrasts remove the effect of a parent's absolute cost.
    rel=residual-avg(residual)[:,None]
    centered=avg(F.smooth_l1_loss(rel,torch.zeros_like(rel),reduction='none'))
    target=F.softmax((-labels/scale).masked_fill(~live,-1.e5),dim=1)
    p=F.log_softmax((-pred/scale).masked_fill(~live,-1.e5),dim=1)
    rank=-(target*p).sum(1)
    return (.20*absolute+.55*centered+.25*rank).mean()


def restore(path):
    with safe_open(path,framework='pt') as f:
        cfg=json.loads(f.metadata()['description'])
    check(cfg['kind']==KIND and cfg['engine']==code() and
          cfg['format'] in ('fp32','int8') and cfg['spec']['mode']==cfg['config']['mode'],
          'wrong model')
    model=Potential(**cfg['spec'])
    if cfg['format']=='int8':model=bytes_model(model)
    z=load_file(path)
    initial=model.state_dict()
    check(set(z)==set(initial) and all(z[k].shape==v.shape and z[k].dtype==v.dtype
          and torch.isfinite(z[k]).all() for k,v in initial.items())
          and all((w>0).all() for k,w in z.items() if k.endswith('.s')),'nonfinite weights')
    model.load_state_dict(z,strict=True)
    return model.eval(),cfg


@torch.inference_mode()
def predict(model,data,batch=16):
    model.eval()
    output=torch.zeros_like(data.live,dtype=torch.float32)
    for idx in torch.arange(len(data.rows)).split(batch):
        inputs,active=data.batch(idx)
        pred=model(*inputs)
        output[idx]=torch.zeros_like(active,dtype=pred.dtype).masked_scatter(active,pred)
    check(torch.isfinite(output).all(),'prediction')
    return output


def train(a,data,seed,mode):
    t=cpu()
    start=time.monotonic()
    path=a.out/(mode+'-'+str(seed))
    path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    z=Potential(mode,a.width,a.layers)
    y,h=data.targets(mode,seed)
    n=len(data.rows)
    cfg=dict(seed=seed,mode=mode,source=data.source,plan=data.plan,labels=h,examples=n,
             lr=a.lr,batch=a.batch,epochs=a.epochs,torch=str(torch.__version__))
    meta=dict(kind=KIND,config=cfg,engine=code(),spec=z.spec)
    key=sha(raw(meta))
    summary=path/'training.json'
    if summary.exists():
        rec=json.loads(summary.read_bytes())
        check(rec['tag']==key and all(sha((path/f).read_bytes())==v for f,v in rec['files'].items()),
              'different completed training')
        print('checked',mode,seed,key,flush=True)
        return True
    state=path/'state.pt'
    initial=path/'initial.safetensors'
    opt=torch.optim.AdamW(z.parameters(),lr=a.lr,weight_decay=.008,foreach=False)
    trace=dict(updates=0,examples=0,history=[])
    if state.exists():
        obj=torch.load(state,map_location='cpu',weights_only=True)
        check(obj['tag']==key and obj['initial']==sha(initial.read_bytes()),'incompatible checkpoint')
        z.load_state_dict(obj['model'])
        opt.load_state_dict(obj['optimizer'])
        trace=obj['trace']
    else:
        tag=export(initial,z,dict(meta,format='fp32',epoch=0))
    def save():
        tmp=state.with_suffix('.next')
        torch.save(dict(tag=key,initial=sha(initial.read_bytes()),model=z.state_dict(),
                   optimizer=opt.state_dict(),trace=trace),tmp)
        tmp.replace(state)
    save()
    nb=math.ceil(n/a.batch)
    total=a.epochs*nb
    print('start',mode,seed,key,n,total,trace['updates'],sum(v.numel() for v in z.parameters()),
          flush=True)
    for step in range(trace['updates']//nb,a.epochs):
        z.train()
        gen=torch.Generator().manual_seed(seed+step+13387)
        order=torch.randperm(n,generator=gen)
        for j,idx in enumerate(order.split(a.batch)):
            if step*nb+j<trace['updates']:continue
            check(step*nb+j==trace['updates'],'bad recovery index')
            lr=a.lr*(.15+.425*(1.+math.cos(math.pi*trace['updates']/total)))
            for group in opt.param_groups:group['lr']=lr
            opt.zero_grad(set_to_none=True)
            x,active=data.batch(idx)
            pred=z(*x)
            mat=torch.zeros_like(active,dtype=pred.dtype).masked_scatter(active,pred)
            loss=objective(mat,y[idx],active,mode)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(z.parameters(),1.5,error_if_nonfinite=True)
            opt.step()
            trace['updates']+=1
            trace['examples']+=len(idx)
            if j+1<nb and (trace['updates']%128==0 or trace['updates']==a.pause):
                save()
                if trace['updates']==a.pause:
                    print('paused',key,trace['updates'],flush=True)
                    return False
        check(trace['examples']==(step+1)*n,'wrong example count')
        trace['history'].append([step+1,loss.item(),grad.item()])
        print('epoch',mode,seed,step+1,round(loss.item(),5),round(cpu()-t,3),
              resource.getrusage(0).ru_maxrss,flush=True)
        save()
        if trace['updates']==a.pause:
            print('paused',key,trace['updates'],flush=True)
            return False
    check(trace['updates']==total and trace['examples']==n*a.epochs and
          len(trace['history'])==a.epochs,'training incomplete')
    files={initial.name:sha(initial.read_bytes())}
    stats={}
    for model,name,kind in ((z,'net.safetensors','fp32'),
                            (bytes_model(z),'net.int8.safetensors','int8')):
        files[name]=export(path/name,model,dict(meta,format=kind,epoch=a.epochs))
        model2,_=restore(path/name)
        pred=predict(model2,data,a.batch)
        delta=pred-y
        best=pred.masked_fill(~data.live,1.e5).argmin(1)
        idx=torch.arange(n)
        earned=(1-y[idx,best]/y[:,0].clamp_min(.266)).clamp_min(0)
        stats[kind]=dict(mae=float(delta[data.live].abs().mean()),fit_gain=float(earned.mean()))
    record=dict(config=cfg,tag=key,trace=trace,files=files,fit=stats)
    sealed(summary,raw(record)+b'\n')
    print('done',mode,seed,files['net.int8.safetensors'],stats,round(cpu()-t,4),
          round(time.monotonic()-start,4),resource.getrusage(0).ru_maxrss,flush=True)
    return True


def run(a):
    freeze()
    torch.set_num_interop_threads(1)
    check(1<=a.epochs<=90 and 1<=a.batch<=128 and .0<a.lr<=.03 and a.pause>=0,'configuration')
    data=Cases(a.input,a.features,'fit')
    print('data',data.source,data.plan,len(data.rows),resource.getrusage(0).ru_maxrss,flush=True)
    for seed in a.seeds:
        for mode in a.modes:
            if not train(a,data,seed,mode):return


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('input','features','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    ap.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    for k,v in dict(epochs=12,batch=16,width=32,layers=2,lr=.002,pause=0).items():
        ap.add_argument('--'+k,type=type(v),default=v)
    run(ap.parse_args())
