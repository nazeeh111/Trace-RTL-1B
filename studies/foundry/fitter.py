"""Fit a complete-cell writer to a distribution over equivalent programs.

Each request names a set of operations. Several structurally distinct
targets may satisfy it. One objective pays once for probability assigned
anywhere in the low-price solution set. A separate term discourages
assigning probability to a token refuted by a prefix counterexample. No
reinforcement learning or implementation outcomes enter this stage.
"""
from curriculum import (Path,np,sha,raw,cpu,boot,load,digest,require,gen,json,Counter,
                        argparse,resource,code as dataset)
from fork import dump
from collections import defaultdict
import math,os,time
torch=gen.torch
F=gen.F
END=gen.END
NT=gen.NT
MODES=('marginal','imitation','uniform','permuted','point','previous','no_witness')


def code():return sha(Path(__file__).read_bytes()+dataset().encode())


class Requests:
    def __init__(self,archive,mode):
        t,self.meta=load(archive)
        self.data=t
        self.mode=mode
        count=len(self.meta['modes'])
        require(0<count<=32 and mode in MODES,'domain')
        self.split=[]
        self.tokens=t['x']!=END
        self.groups=[]
        table=defaultdict(list)
        # The previous-teacher ablation samples exactly the same requests
        # with the earlier comparison archive in place of the richer one.
        for query,fold,arm,rank,idx,price in t['requests'].tolist():
            if arm==int(mode!='previous'):
                require(len(table[query,fold])==rank and int(t['mask'][idx])&query==query,'witness')
                table[query,fold].append((idx,price))
        self.masks=[]
        for (q,f),group in table.items():
            require(1<=len(group)<=self.meta['count'] and 0<=f<=1,'bad group')
            self.groups.append(group)
            self.masks.append(q)
            self.split.append(f)
        self.folds=[np.flatnonzero(np.array(self.split)==i) for i in (0,1)]
        require(len(self.groups)==len(set(self.masks))==self.meta['requests']
                and all(len(v) for v in self.folds),'invalid split')

    def batches(self,which,a,epoch):
        rng=np.random.default_rng(a.seed+epoch*5417+which)
        ids=self.folds[which]
        if which==0:ids=rng.permutation(ids)
        for i in range(0,len(ids),a.batch):
            q=ids[i:i+a.batch]
            size=[len(self.groups[j]) for j in q]
            m=max(size)
            rows=[y for j in q for y in self.groups[j]]
            index=np.array([j for j,p in rows])
            # One fixed hardware query per group. No per-program target
            # cost, pin count or path-length hints enter the input.
            need=np.repeat(np.array(self.masks,dtype=np.uint32)[q],size)
            intent=np.stack([gen.specify(y,self.meta['modes']) for y in need])
            target=torch.from_numpy(np.pad(intent,((0,0),(0,3))))
            grid=np.zeros((len(q),m),np.int64)
            price=np.full((len(q),m),1.e6,np.float32)
            pos=0
            for l,j in enumerate(q):
                n=size[l]
                grid[l,:n]=np.arange(pos,pos+n)
                values=[p/1024. for _,p in self.groups[j]]
                if self.mode=='permuted' and which==0:
                    values=np.random.default_rng(int(self.masks[j])+a.seed).permutation(values)
                price[l,:n]=values
                pos+=n
            t=self.data
            n=int(self.tokens[index].sum(1).max())
            y=t['x'][index,:n]
            state=t['state'][index,:n]
            prev=F.pad(torch.from_numpy(y[:,:-1]).long(),(1,0),value=gen.START)
            steps=t['offsets'][index,None]+np.arange(n)
            steps[y==END]=-1
            hits=t['hits'][steps]
            facts=gen.evidence(hits,need)
            if self.mode=='no_witness':facts.fill(0)
            bad=(hits&need[:,None,None])!=need[:,None,None]
            bad[y==END]=False
            yield (prev,torch.from_numpy(state),target,torch.from_numpy(facts)),\
                   torch.from_numpy(y).long(),torch.from_numpy(bad),torch.from_numpy(grid),\
                   torch.from_numpy(price)


def terms(logits,tokens,bad,index,bill,mode,a):
    used=tokens!=END
    require(torch.isfinite(logits).all() and not bad.gather(-1,tokens[:,:,None]).any(),'illegal target')
    scaled=logits.masked_fill(bad,-1.e4)
    selected=logits.gather(-1,tokens[:,:,None]).squeeze(-1)
    logz=logits.logsumexp(-1)
    legal=scaled.logsumexp(-1)
    logp=((selected-legal)*used).sum(1)
    impossible=((logz-legal)*used).sum(1)
    direct=((selected-logz)*used).sum(1)
    lengths=used.sum(1)
    denom=lengths.float().clamp_min(1)
    pad=bill>1.e5
    diverse=(bill-bill.amin(1,keepdim=True))/a.temperature
    logmass=logp[index]-diverse
    probs=(-diverse).masked_fill(pad,-1.e5).softmax(1)
    if mode=='uniform':probs=(~pad).float()/((~pad).float().sum(1,keepdim=True))
    if mode=='imitation':
        probs=torch.zeros_like(probs)
        probs[:,0]=1.
    supervised=-((direct/denom)[index]*probs).sum(1)
    n=denom[index[:,0]]
    # The probability of the union is the sum over distinct complete
    # prefix codes. The grammar has a deterministic stopping condition.
    marginal=-logmass.masked_fill(pad,-1.e5).logsumexp(1)/n
    proof=((impossible/denom)[index]*probs).sum(1)
    if mode in ('imitation','uniform','point'):obj=supervised
    else:
        alpha=a.mass
        obj=alpha*marginal+(1.-alpha)*supervised
        if mode!='no_witness':obj=obj+a.avoid*proof
    top=logits.detach().argmax(-1)
    masked=scaled.detach().argmax(-1)
    hit=lambda choice:((choice==tokens)|~used).all(1)
    def any_of(flags):return int((flags[index]&~pad).any(1).sum())
    chosen=logp.detach()[index].masked_fill(pad,-1.e5).argmax(1)
    excess=bill.gather(1,chosen[:,None]).squeeze(1)-bill.amin(1)
    quantities=dict(requests=len(index),programs=len(tokens),tokens=int(used.sum()),
        grammar=any_of(hit(top)),constrained=any_of(hit(masked)),
        first=int(hit(masked)[index[:,0]].sum()),correct=int(((masked==tokens)&used).sum()),
        raw_correct=int(((top==tokens)&used).sum()),best=int((excess==0).sum()),
        excess=float(excess.sum()),nll=-float(direct.detach().sum()),
        violations=int(bad.gather(-1,top[:,:,None]).sum()),loss=float(obj.detach().sum()),
        margin=float(marginal.detach().sum()),blocked=float(proof.detach().sum()))
    return obj.mean(),quantities


def cycle(net,loader,mode,a,opt=None):
    net.train(opt is not None)
    counts=Counter()
    with torch.set_grad_enabled(opt is not None):
        for inputs,tokens,bad,index,bill in loader:
            if opt is not None:opt.zero_grad(set_to_none=True)
            logits,_,_=net(*inputs)
            loss,values=terms(logits,tokens,bad,index,bill,mode,a)
            counts.update(values)
            if opt is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
    counts.update(bits=counts['nll']/counts['tokens']/math.log(2.))
    return dict(counts)


def run(a):
    boot()
    t=cpu()
    torch.manual_seed(a.seed)
    data=Requests(a.data,a.mode)
    net,parent=gen.load(a.net)
    setup=parent['info']['setup']
    require(parent['precision']=='int8' and digest(a.net)==data.meta['parent']
          and setup['modes']==data.meta['modes'] and setup.get('config',dict(mode='full'))['mode']=='full','initial policy')
    if a.mode=='no_witness':net.spec['view']='root'
    require(1<=a.epochs<=40 and 1<=a.batch<=512 and 0<=a.mass<=1 and
          a.temperature>0 and a.lr>0 and a.avoid>=0,'optimization')
    plan=dict(engine=code(),data=digest(a.data),parent=digest(a.net),algorithm=a.mode,
        options={k:v for k,v in vars(a).items() if not isinstance(v,Path) and k!='pause'})
    job=sha(raw(plan))
    a.out.mkdir(exist_ok=True,parents=True)
    dst=a.out/'training.json'
    recovery=a.out/'local-checkpoint.pt'
    if dst.exists():require(json.loads(dst.read_bytes())==plan,'different experiment')
    else:dst.write_bytes(raw(plan)+b'\n')
    optimizer=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.02)
    def assess(model):return cycle(model,data.batches(1,a,0),a.mode,a)
    if recovery.exists():
        ckpt=torch.load(recovery,map_location='cpu',weights_only=True)
        require(ckpt['job']==job,'wrong checkpoint')
        log=ckpt['log']
        net.load_state_dict(ckpt['net'])
        optimizer.load_state_dict(ckpt['optimizer'])
        del ckpt
    else:log=dict(before=assess(net),history=[])
    print('run',job,a.mode,len(data.groups),log['before'],round(cpu()-t,5),flush=True)
    def release(epoch,name,quant):
        info=dict(setup=setup,job=job,step=epoch,adaptation=plan)
        return dump(net,a.out/(name+'.safetensors'),info,quant)
    for k in range(len(log['history'])+1,a.epochs+1):
        t0=cpu()
        moment=time.monotonic()
        lr=a.lr*(.1+.9*math.cos(.5*math.pi*(k-1)/a.epochs)**2)
        for g in optimizer.param_groups:g['lr']=lr
        train=cycle(net,data.batches(0,a,k),a.mode,a,optimizer)
        elapsed=cpu()-t0
        valid=assess(net)
        rep=dict(epoch=k,lr=lr,train=train,valid=valid,cpu=cpu()-t0,wall=time.monotonic()-moment,
           train_cpu=elapsed,peak=resource.getrusage(0).ru_maxrss)
        log['history'].append(rep)
        tmp=recovery.with_suffix('.writing')
        torch.save(dict(job=job,net=net.state_dict(),optimizer=optimizer.state_dict(),log=log),tmp)
        os.replace(tmp,recovery)
        print(k,round(train['bits'],5),valid['grammar'],valid['constrained'],valid['best'],
              round(valid['excess'],3),round(valid['bits'],4),round(elapsed,4),rep['peak'],flush=True)
        if k==a.pause:return
    # Use a fixed horizon. The internal diagnostics cannot choose an epoch.
    full=release(a.epochs,'final',False)
    signed=release(a.epochs,'final.int8',True)
    restored,card=gen.load(a.out/'final.int8.safetensors')
    require(card['info']['job']==job and card['precision']=='int8','invalid export')
    log.update(job=job,fp32=full,int8=signed,signed=assess(restored),parameters=gen.describe(restored))
    summary=a.out/'metrics.json'
    if summary.exists():require(json.loads(summary.read_bytes())==log,'different results')
    else:summary.write_bytes(raw(log)+b'\n')
    print('fitted',signed,log['signed'],sum(x['cpu'] for x in log['history']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('net','data','out'):p.add_argument(k,type=Path)
    for k,v in dict(epochs=5,lr=.00055,avoid=.25,mass=.72,temperature=.85,batch=32,
                    seed=4217,pause=0).items():p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--mode',choices=MODES,default='marginal')
    run(p.parse_args())

