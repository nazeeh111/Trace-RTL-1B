"""Infer a hidden steering function, then realize exact output exceptions.

An inferred symbol never changes the table contract. It creates an internal
signal. All mismatches with the specified outputs require actual correction
gates and every finished circuit undergoes exhaustive symbolic replay.
"""
from routing import (Path,np,Graph,Table,lru_cache,raw,check,version,sha,verify,
                     emit,render,selector,C)
from oracle import DP,revision
from chooser import torch,nn,F,store,read,quantized,dynamic,replace,file_sha,FORGE
from tablegen import write,read as document,restore as source
from alternatives import risk,summary,version as pricing
import random
import time

K=8
DIM=48
KIND='trace-analogy-1'


def code():
    return sha(Path(__file__).read_bytes()+Path(__file__).with_name('analog.cpp').read_bytes()+
               (FORGE/'recover/package.py').read_bytes()+(pricing()+revision()+version()).encode())


@lru_cache(None)
def library():
    fn=C.CDLL(str(Path(__file__).with_name('_analog.so'))).analog
    arr=lambda t:np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS')
    I=C.c_int
    fn.argtypes=[I,I,I,arr(np.int32),I,arr(np.int32),I,I,arr(np.int32),arr(np.float32)]
    fn.restype=I
    return fn


def probe(visible,positions=None):
    n,w=visible.shape
    flat=visible.reshape(-1)
    ids=flat[flat>1]
    # Number visible labels by order of first occurrence, never by value.
    _,idx=np.unique(ids,return_index=True)
    symbols=np.concatenate([np.array([0,1],np.int32),ids[np.sort(idx)]])
    check(flat.dtype==np.int32 and -1<=flat.min() and 0<=flat.max()<=200001 and len(symbols)<=1024,
          'out of range')
    ren=np.full(max(int(flat.max())+2,3),-1,np.int32)
    ren[symbols]=np.arange(len(symbols))
    hidden=np.ascontiguousarray(ren[flat],np.int32)
    if positions is None:positions=np.flatnonzero(hidden<0)
    pos=np.ascontiguousarray(positions,np.int32)
    check(pos.ndim==1 and 0<len(pos)<=len(flat),'query size')
    val=np.full((len(pos),K),-1,np.int32)
    x=np.zeros((len(pos),K,DIM),np.float32)
    check(library()(n,w,len(symbols),hidden,len(pos),pos,K,DIM,val,x)==1,'analogy graph')
    check((val[:,0]>=0).all() and (val<len(symbols)).all() and np.isfinite(x).all(),'observations')
    return pos,np.where(val<0,-1,symbols[val]),x


def blindfold(t,seed,limit=40):
    rng=np.random.default_rng(seed)
    n,w=t.data.shape
    amount=int(rng.integers(1,min(n-1,n//2)+1))
    if seed%4==0:
        holes=rng.uniform(size=(n,w))<rng.uniform(.1,.5)
        holes[0,0]=False
        holes[-1,-1]=True
    else:
        rows=rng.choice(n,size=amount,replace=False)
        holes=np.zeros_like(t.data,bool)
        holes[rows]=True
    pos=np.flatnonzero(holes)
    if len(pos)>limit:pos=np.sort(rng.choice(pos,size=limit,replace=False))
    visible=np.where(holes,-1,t.data)
    p,v,x=probe(visible,pos)
    y=t.data.reshape(-1)[p,None]==v
    return x,v>=0,y


class Analog(nn.Module):
    """Vote messages across relation types and competing visible literals."""
    def __init__(self,h=24,depth=2,ablation='all'):
        super().__init__()
        check(8<=h<=128 and 0<=depth<=4 and ablation in ('all','local','counts'),'configuration')
        self.cfg=dict(h=h,depth=depth,ablation=ablation)
        self.rel=nn.Parameter(torch.randn(1,1,8,5)*.25)
        self.project=nn.Sequential(nn.Linear(10,h),nn.GELU(),nn.Linear(h,h))
        self.mix=nn.Linear(h*2+8,h)
        self.msg=nn.ModuleList(nn.Sequential(nn.Linear(h*3,h*2),nn.SiLU(),nn.Linear(h*2,h))
                               for _ in range(depth))
        self.norm=nn.ModuleList(nn.LayerNorm(h) for _ in range(depth))
        self.end=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,1))

    def forward(self,input,mask):
        r=input[:,:,:40].reshape(-1,K,8,5)
        if self.cfg['ablation']=='local':
            r=r.clone()
            r[:,:,1:6]=0
            r[:,:,7]=0
        if self.cfg['ablation']=='counts':
            r=r.clone()
            r[:,:,:,1:]=0
        h=self.project(torch.cat([r,self.rel.expand_as(r)],-1))
        out=self.mix(torch.cat([h.mean(2),h.amax(2),input[:,:,40:]],-1))
        live=mask.unsqueeze(-1)
        for layer,norm in zip(self.msg,self.norm,strict=True):
            maximum=out.masked_fill(~live,-1e6).amax(1,keepdim=True)
            mean=(out*live).sum(1,keepdim=True)/live.sum(1,keepdim=True)
            q=torch.cat([out,maximum.expand_as(out),mean.expand_as(out)],-1)
            out=norm(out+layer(q))
        return self.end(out).squeeze(-1).masked_fill(~mask,-1e6)


def save(net,path,training,int8=False):
    state=dict(net.state_dict())
    if int8:
        for k,m in net.named_modules():
            if isinstance(m,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(path,state,dict(kind=KIND,structure=code(),training=training,config=net.cfg,
                                 precision='int8' if int8 else 'float32'))


def restore(file):
    info,state=read(file)
    check(info['kind']==KIND and info['structure']==code(),'analogy version')
    net=Analog(**info['config'])
    check(all(torch.isfinite(a).all() for a in state.values()),'invalid weights')
    edits={}
    if info['precision']=='int8':
        for k,m in net.named_modules():
            if not isinstance(m,nn.Linear):continue
            q=state.pop(k+'.int8')
            s=state.pop(k+'.scale')
            state[k+'.weight']=q.float()*s[:,None]
            edits[k]=dynamic(q,s,state[k+'.bias'])
    else:check(info['precision']=='float32','precision')
    net.load_state_dict(state,strict=True)
    for k,v in edits.items():replace(net,k,v)
    return net.eval(),info


def hypotheses(t):
    """Propose hidden entries using only frequencies of repeated symbols."""
    data=t.data
    r,w=data.shape
    seen=set()
    ids,inv,cnt=np.unique(data,axis=0,return_inverse=True,return_counts=True)
    inv=inv.reshape(-1)
    modes=[]
    if len(ids)>1 and cnt.max()>=2:
        # Whole exceptional words or all repeated words.
        modes.append(('word',np.broadcast_to((inv==cnt.argmax())[:,None],data.shape)))
        modes.append(('multi',np.broadcast_to((cnt[inv]>=2)[:,None],data.shape)))
    columns=[]
    for col in data.T:
        s,y,f=np.unique(col,return_counts=True,return_inverse=True)
        y=y.reshape(-1)
        columns.append(np.zeros_like(col,bool) if len(s)<2 or f.max()<max(2,r//6) else y==f.argmax())
    peak=np.stack(columns,1)
    modes.extend([('literal',peak),('rail',data<2)])
    # Repeated data inside a mode, such as sign extension or broadcast.
    echo=[]
    for row in data:
        _,p,h=np.unique(row,return_counts=True,return_inverse=True)
        echo.append(h[p.reshape(-1)]>=max(2,w//5))
    modes.append(('echo',np.stack(echo)))
    for name,mask in modes:
        key=np.packbits(mask).tobytes()
        if key in seen or not mask.any() or mask.all():continue
        seen.add(key)
        yield name,mask


def classic(name,x,live):
    value=np.expm1(x[:,:,:40]).reshape(-1,K,8,5)
    if name=='plurality':sc=value[:,:,:,0].sum(2)
    elif name=='column':sc=value[:,:,0,0]
    elif name=='distance':sc=value[:,:,0,4]
    elif name=='translation':sc=value[:,:,1,3]+.25*value[:,:,2,3]
    elif name=='cube':sc=value[:,:,3,3]+.25*value[:,:,4,3]
    elif name=='strong':sc=value[:,:,1,3]+value[:,:,3,3]+value[:,:,5,3]+value[:,:,7,4]+.2*value[:,:,0,4]
    elif name=='first':sc=-np.broadcast_to(np.arange(K,dtype=np.float32),live.shape)
    else:raise ValueError(name)
    return np.where(live,sc,-1e6)


@torch.no_grad()
def rank(net,x,live):
    if isinstance(net,str):return classic(net,x,live)
    xx=torch.from_numpy(x)
    mask=torch.from_numpy(live)
    result=torch.cat([net(o,m) for o,m in zip(xx.split(512),mask.split(512),strict=True)]).numpy()
    check(np.isfinite(result).all(),'invalid predictions')
    return result


def infer(t,mask,net,shuffle=False):
    p,v,x=probe(np.where(mask,-1,t.data))
    score=rank(net,x,v>=0)
    if shuffle:
        order=np.random.default_rng(1673).permutation(len(p))
        score=np.where(v>=0,score[order],-1e9)
    pred=v[np.arange(len(v)),score.argmax(1)]
    check((pred>=0).all(),'unassigned entry')
    return pred


def truth(v):
    return int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little')


def splice(t,mask,proposal,steps=None):
    check(mask.shape==t.data.shape and mask.dtype==bool and mask.sum()==len(proposal),'imputation mask')
    labels=np.asarray(proposal)
    check(labels.ndim==1 and labels.min()>=0 and labels.max()<=2*t.inputs+1,'prediction range')
    base=t.data.copy()
    base[mask]=labels
    if steps is None:steps=DP(base).best[1]
    g=Graph(t.inputs+t.selectors)
    signals=tuple(2*(t.inputs+i+1) for i in range(t.selectors))
    guess=render(g,signals,base,steps)
    cache={}
    out=[]
    for i,value in enumerate(guess):
        y=value
        column=t.data[:,i]
        wrong=column!=base[:,i]
        # Spend a gate only for a class with a mismatch. Extending the
        # repair to already correct entries may share its selector.
        for symbol in np.unique(column[wrong]):
            need=(column==symbol)&mask[:,i]
            pred=selector(g,signals,truth(need),cache)
            y=g.MUX(pred,y,int(symbol))
        out.append(y)
    g.out=out
    final=verify(t,g.prune())
    g.out=guess
    bare=g.prune()
    return final,dict(steps=steps,prediction=list(map(int,labels)),graph=sha(final.binary()),
                      initial=bare.score(),finished=final.score(),disagreements=int((t.data!=base).sum()))


def test():
    from tablegen import create,FAMILIES
    ticks=time.process_time()
    examples=cases=corrupt=0
    for family in FAMILIES['train']:
        for number in range(3):
            t=create(family,number)
            if t is None:continue
            for name,mask in hypotheses(t):
                v=infer(t,mask,'strong')
                g,details=splice(t,mask,v)
                h,r=splice(t,mask,details['prediction'],details['steps'])
                check(raw(details)==raw(r) and h.binary()==g.binary(),'certificate')
                cases+=1
                examples+=len(v)
                g.out[0]^=1
                try:verify(t,g)
                except ValueError:corrupt+=1
                else:raise ValueError('missed corruption')
    print(cases,examples,corrupt,time.process_time()-ticks)


if __name__=='__main__':test()
