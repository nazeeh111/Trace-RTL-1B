"""Neural prefix-code generator conditioned on an instruction set.

The generated object is an executable, shared multi-output circuit.
Validation groups share no complete programmable tables with fitting.
The entire compiler bank belongs to synthetic TRAIN. This internal
likelihood check is not a test of transfer to another CPU or family.
"""
from language import (Path,np,sha,raw,json,require,read,restore,unpack,pack,assignments,
          training,Program,truth,Spectrum,Instantiated,validate,torch,cpu,resource,Counter,
          argparse,challenge,CELLS,PIN_LIMIT,code as tokens,Machine,STEPS,START,END,NT,META,
          BLOCK,PIN,WIRE,NODE,ARGS,alphabet,decode,outcome_set,stream)
import torch.nn as nn
import torch.nn.functional as F
import math
import os
import time
from safetensors.torch import save_file
from safetensors import safe_open


def code():return sha(Path(__file__).read_bytes()+tokens().encode())


class Scribe(nn.Module):
    def __init__(self,profiles,width=128,depth=2):
        super().__init__()
        require(1<=profiles<=64 and 16<=width<=640 and 1<=depth<=8,'model shape')
        self.spec=dict(profiles=profiles,width=width,depth=depth)
        self.read=nn.Embedding(NT,width)
        self.parents=nn.Embedding(NT,width//4)
        self.intent=nn.Sequential(nn.Linear(profiles+3,width),nn.SiLU(),nn.Linear(width,width))
        self.coordinates=nn.Sequential(nn.Linear(width//4+7,width),nn.SiLU(),nn.Linear(width,width))
        self.core=nn.LSTM(width,width,depth,batch_first=True)
        self.output=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,NT))
        self.estimate=nn.Linear(width,profiles)
        self.register_buffer('scale',torch.tensor([1.,2.,10.,8.,10.,42.,32.]))
        self.register_buffer('index',torch.tensor([0,2,3,4,5,6,7]))

    def forward(self,previous,context,condition,state=None):
        parent=self.parents(context[:,:,1].long())
        coords=context.index_select(-1,self.index).to(torch.float32)/self.scale
        # No access to future nodes, program length or true profile except
        # through the request supplied at both training and generation.
        code=self.read(previous)+self.coordinates(torch.cat([coords,parent],-1))
        code=code+self.intent(condition)[:,None,:]
        h,tail=self.core(code,state)
        return self.output(h),self.estimate(h),tail


def describe(net):return sum(t.numel() for t in net.parameters())


def save_net(net,path,info,quant=False):
    d=net.state_dict()
    q={}
    for k,x in d.items():
        if quant and x.ndim==2:
            scale=x.abs().amax(1,keepdim=True).clamp_min(1.e-8)/127.
            x=(x/scale).round().clamp(-127,127).to(torch.int8)
            q[k+'.scale']=scale
        q[k]=x
    metadata=dict(info=info,cfg=net.spec,parameters=describe(net),code=code(),
                  precision='int8' if quant else 'fp32')
    tmp=path.with_suffix('.part')
    save_file(q,str(tmp),metadata={'version':raw(metadata).decode()})
    os.replace(tmp,path)
    return sha(path.read_bytes())


def open_net(path):
    with safe_open(str(path),framework='pt',device='cpu') as data:
        s=json.loads(data.metadata()['version'])
        require(s['code']==code() and s['precision'] in ('int8','fp32'),'model source')
        net=Scribe(**s['cfg'])
        require(s['parameters']==describe(net),'incompatible parameters')
        d={}
        names=set()
        for k,ref in net.state_dict().items():
            t=data.get_tensor(k)
            names.add(k)
            if s['precision']=='int8' and ref.ndim==2:
                scale=data.get_tensor(k+'.scale')
                names.add(k+'.scale')
                require(t.dtype==torch.int8 and scale.shape==(ref.size(0),1)
                    and scale.dtype==torch.float32 and (scale>0).all(),'malformed row')
                t=t.float()*scale
            require(t.dtype==ref.dtype and t.shape==ref.shape and torch.isfinite(t).all(),'bad tensor')
            if k in ('index','scale'):require(torch.equal(t,ref),'wrong context')
            d[k]=t
        require(set(data.keys())==names,'extra weights')
        net.load_state_dict(d)
    return net.eval(),s


def condition(target,fee,pins,path):
    return torch.cat([target.float(),torch.stack(((fee.float()-40.)/5.,(pins.float()-5.)/2.,
                                                   (path.float()-2.)/2.),dim=1)],dim=1)


def read_corpus(path,limit=0):
    with np.load(path,allow_pickle=False) as f:
        x,s,z,labels,group=[torch.from_numpy(f[k]) for k in ('x','state','z','fee','family')]
        meta=json.loads(f['meta'].tobytes())
    require(meta['source']==tokens() and meta['programs']==len(s)==len(x)==len(z),'changed corpus')
    require(alphabet()==meta['tokens'] and z.size(1)==len(meta['modes']),'codebook')
    flag=group[:,0]<26
    use=flag.nonzero().flatten()
    train=(~flag).nonzero().flatten()
    if limit:
        rng=np.random.default_rng(2718)
        train=train[rng.permutation(len(train))[:limit]]
        use=use[rng.permutation(len(use))[:max(64,limit//10)]]
    return (x,s,z,labels),train,use,meta


def loader(data,indices,a,train,epoch):
    x,s,z,labels=data
    gen=torch.Generator().manual_seed(a.seed+epoch*3691)
    perm=torch.randperm(len(indices),generator=gen)
    order=indices.index_select(0,perm)
    for start in range(0,len(indices),a.batch):
        ix=order[start:start+a.batch]
        y=x[ix]
        n=int((y!=END).sum(dim=1).max())
        y=y[:,:n].long()
        prefix=F.pad(y[:,:-1],(1,0),value=START)
        use=y!=END
        controls=s[ix,:n,:]
        target=z[ix].float()
        tags=labels[ix]
        request=target
        if train:
            # A full table also solves any subset of its operations.
            withheld=torch.rand(target.shape,generator=gen)
            level=.45*torch.rand((len(ix),1),generator=gen).square()
            request=request*(withheld>level)
        intent=condition(request,tags[:,0],tags[:,1],tags[:,6])
        if a.mode=='unconditional':intent*=0
        elif a.mode=='price':intent[:,:-3]=0
        elif a.mode=='unordered':
            intent[:,:-3]=intent[torch.randperm(len(ix),generator=gen),:-3]
        yield prefix,controls,intent,y,use,target


def cycle(net,batches,opt=None):
    train=opt is not None
    net.train(train)
    tokens=0
    loss=aux=correct=lines=ok=0
    with torch.set_grad_enabled(train):
        for x,s,c,y,live,z in batches:
            if train:opt.zero_grad(set_to_none=True)
            p,v,_=net(x,s,c)
            main=F.cross_entropy(p.flatten(0,1),y.flatten(),ignore_index=END,reduction='sum')
            count=int(live.sum())
            tail=v[torch.arange(len(x)),live.sum(dim=1)-1]
            secondary=F.binary_cross_entropy_with_logits(tail,z)
            if train:
                (main/count+.15*secondary).backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.25,error_if_nonfinite=True)
                opt.step()
            tokens+=count
            loss+=float(main.detach())
            aux+=float(secondary.detach())*len(x)
            right=(p.detach().argmax(-1)==y)
            correct+=int((right & live).sum())
            ok+=int((right|~live).all(1).sum())
            lines+=len(x)
    require(tokens and lines,'empty fold')
    return dict(n=lines,tokens=tokens,loss=round(loss/tokens,7),bits=round(loss/tokens/math.log(2.),6),
                auxiliary=round(aux/lines,6),accuracy=round(correct/tokens,6),teacher_forced_exact=ok)


def train(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    start=cpu()
    wall=time.monotonic()
    data,fit,val,meta=read_corpus(a.corpus,a.limit)
    net=Scribe(len(meta['modes']),a.width,a.layers)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.012,foreach=False)
    folder=a.out
    folder.mkdir(parents=True,exist_ok=True)
    args={k:getattr(a,k) for k in ('mode','limit','layers','width','seed','lr','epochs','batch')}
    recipe=dict(corpus=sha(a.corpus.read_bytes()),code=code(),config=args,parameters=describe(net),
                sizes=[len(fit),len(val)],modes=meta['modes'])
    identity=sha(raw(recipe))
    file=folder/'resume.pt'
    record=dict(identity=identity,recipe=recipe,history=[],digests={})
    print('start',identity,args,recipe['sizes'],describe(net),flush=True)
    def publish(name,epoch):
        for q in [False,True]:
            path=folder/(name+('.int8' if q else '')+'.safetensors')
            record['digests'][path.name]=save_net(net,path,dict(epoch=epoch,recipe=recipe),q)
            other,_=open_net(path)
            if not q:require(all(torch.equal(t,net.state_dict()[k]) for k,t in other.state_dict().items()),
                             'changed export')
    if file.exists():
        state=torch.load(file,map_location='cpu',weights_only=True)
        record=state['record']
        require(record['identity']==identity and record['recipe']==recipe,'wrong checkpoint')
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        print('restored',len(record['history']),flush=True)
    else:
        publish('initial',0)
        record['untrained']=cycle(net,loader(data,val,a,False,0))
        print('initial',record['untrained'],flush=True)
    history=record['history']
    best=min((x['val']['loss'] for x in history),default=float('inf'))
    for i in range(1+len(history),1+a.epochs):
        rate=a.lr*(.12+.88*math.cos(.5*math.pi*(i-1)/a.epochs)**2)
        for params in opt.param_groups:params['lr']=rate
        t=cpu()
        w=time.monotonic()
        result=cycle(net,loader(data,fit,a,True,i),opt)
        dt=cpu()-t
        training_wall=time.monotonic()-w
        scores=cycle(net,loader(data,val,a,False,0))
        history.append(dict(epoch=i,train=result,val=scores,cpu=cpu()-t,training_cpu=dt,wall=time.monotonic()-w,
                         train_wall=training_wall,peak_kib=resource.getrusage(0).ru_maxrss))
        if scores['loss']<best:
            best=scores['loss']
            publish('selected',i)
            record['selected']=i
        tmp=file.with_suffix('.tmp')
        torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),record=record),tmp)
        os.replace(tmp,file)
        print(i,'bits',result['bits'],'validation',scores,'tokens/cpu s',round(result['tokens']/dt),
              'tokens/wall s',round(result['tokens']/training_wall),'rss',resource.getrusage(0).ru_maxrss,
              'cpu',round(cpu()-start,2),flush=True)
        if i==a.pause:return
    publish('final',a.epochs)
    qnet,_=open_net(folder/'selected.int8.safetensors')
    record['quantized']=cycle(qnet,loader(data,val,a,False,0))
    record['session_cpu']=cpu()-start
    record['session_wall']=time.monotonic()-wall
    (folder/'learn.json').write_bytes(raw(record)+b'\n')
    print('selected',record['selected'],record['quantized'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('corpus','out'):p.add_argument(k,type=Path)
    for k,d in dict(seed=3193,width=128,layers=2,batch=160,lr=.004,epochs=20,pause=0,limit=0).items():
        p.add_argument('--'+k,type=type(d),default=d)
    p.add_argument('--mode',choices=['full','price','unconditional','unordered'],default='full')
    train(p.parse_args())

