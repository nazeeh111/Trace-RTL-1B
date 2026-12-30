"""Distill the relative outcomes of a writer's own word constructions.

A log probability is attached to an entire legal DAG, not a nominated
class. The list and each candidate are fixed before simulation. Use a
calibrated pairwise regression on within-task ratios of implementation
area, with all late designs below every on-time alternative. This is
offline supervised post-training. No reward model is called at inference.
"""
from choices import (Path,sha,raw,json,require,np,cpu,boot,resource,gen,torch,Counter,
            defaultdict,digest,argparse,load,code as archive)
from fork import dump
import math,os,time
F=gen.F
END=gen.END
MODES=('direct','delta','best','late','raw','fee','prices_only','shuffled',
        'no_evidence','symbolic','only_success')


def code():return sha(Path(__file__).read_bytes()+archive().encode())


class Lessons:
    def __init__(self,path):
        d,self.head=load(path)
        self.d=d
        t=d['groups']
        self.folds=[]
        self.members=[]
        seen=set()
        for j,x in enumerate(d['context']):
            rows=np.flatnonzero(t[:,1]==j)
            r=t[rows]
            require(len(r)>=2 and (r[:,:4]==r[0,:4]).all() and
                np.array_equal(r[:,4],np.arange(len(r))) and len(set(r[:,5]))==len(r),
                'broken choice group')
            self.folds.append(int(r[0,2]))
            self.members.append(rows)
            q=int(r[0,3])
            require(q not in seen,'split')
            seen.add(q)
        self.split=[np.flatnonzero(np.array(self.folds)==j) for j in (0,1)]
        require(all(len(q) for q in self.split) and len(self.folds)==sum(map(len,self.split)),
             'empty partition')
        a,s,_,fee=d['values'][:,:4].T
        require((a>0).all() and (s<2.).all() and np.isfinite(s).all() and
              (fee>=0).all(),'price link')
        self.ref=torch.zeros(len(a))
        self.prior=None

    def batches(self,idx,batch):
        d=self.d
        modes=self.head['modes']
        for start in range(0,len(idx),batch):
            groups=idx[start:start+batch]
            sets=[self.members[k] for k in groups]
            ix=np.concatenate(sets)
            t=d['groups'][ix]
            m=t[:,3].astype(np.uint32)
            ids=t[:,5]
            require(np.all(d['mask'][ids]&m==m),'unsupported task')
            gold=d['x'][ids]
            n=int((gold!=END).sum(1).max())
            g=gold[:,:n]
            steps=d['offsets'][ids,None]+np.arange(n)
            steps[g==END]=-1
            hits=d['hits'][steps]
            facts=gen.evidence(hits,m)
            denied=(hits&m[:,None,None])!=m[:,None,None]
            denied[g==END]=False
            access=torch.from_numpy(denied)
            inp=np.stack([gen.specify(v,modes) for v in m])
            inp=np.concatenate([inp,d['context'][t[:,1]]],axis=1)
            target=torch.from_numpy(g).long()
            prev=F.pad(target[:,:-1],(1,0),value=gen.START)
            args=(prev,torch.from_numpy(d['state'][ids,:n]),torch.from_numpy(inp),torch.from_numpy(facts))
            values=torch.from_numpy(d['values'][ix])
            sizes=tuple(map(len,sets))
            yield args,target,access,values,sizes,ix


def logp(net,args,y,excluded):
    logits,_,_=net(*args)
    use=y!=END
    require(torch.isfinite(logits).all() and not excluded.gather(-1,y[:,:,None]).any(),
         'invalid action')
    pred=logits.gather(-1,y[:,:,None]).squeeze(-1)
    legal=logits.masked_fill(excluded,-1.e4)
    lp=((pred-legal.logsumexp(-1))*use).sum(1)
    rawp=((pred-logits.logsumexp(-1))*use).sum(1)
    return lp,rawp/use.sum(1)


def distance(v,mode):
    area,slack,gates,fee,depth=v[:,:5].T
    late=slack<0.
    gap=area.log()-area.log().min()
    # The worst on-time price cannot fall behind the best missed one.
    # When all miss, minimize negative slack before considering area.
    bad=gap.max()+.10-slack.clamp_max(0.)*.25+.05*gap
    if mode=='fee' or mode=='symbolic':return (fee.clamp_min(1.).log()-fee.clamp_min(1.).log().min())
    if mode=='raw':return (gates.log()-gates.log().min())
    if mode=='prices_only':return gap
    if mode=='only_success':return .12*late.float()
    if mode=='late':return gap+.07*F.softplus((.05-slack)/.05)
    return torch.where(late,bad,gap)


def objective(pred,sft,prior,d,mode):
    # Use a signed score for a log-cost ratio. Flatten extreme negative
    # tail probabilities smoothly, to limit one outlier's gradient.
    centered=pred-prior if mode=='delta' else pred
    score=8.*torch.asinh(centered/8.)
    target=(d[:,None]-d[None,:])/.05
    change=(score[:,None]-score[None,:])/3.
    mask=torch.triu(torch.ones_like(target,dtype=torch.bool),1)
    a=target[mask]
    b=change[mask]
    pair=F.smooth_l1_loss(b,-a.clamp(-3,3))
    ordinal=(F.softplus(a.sign()*b)*a.abs().clamp(max=1.)).mean()
    ideal=(-d/.035).softmax(0)
    clone=-torch.sum(sft*ideal)
    if mode in ('best','symbolic'):
        w=d==d.min()
        return -sft[w].mean()
    return (.44*pair+.36*ordinal+.20*clone)


@torch.no_grad()
def assess(data,score,which):
    totals=Counter()
    for j in data.split[which]:
        ids=data.members[j]
        obs=torch.from_numpy(data.d['values'][ids])
        d=distance(obs,'direct')
        s=score[ids]
        require(torch.isfinite(s).all(),'missing score')
        offer=int(s.argmax())
        ok=obs[:,1]>=0
        x,z=torch.triu_indices(len(ids),len(ids),1)
        det=(d[x]-d[z])*(s[z]-s[x])
        totals.update(cases=1,programs=len(obs),first=int(offer==d.argmin()),
              ties=int(d[offer]==d.min()),late=int(not ok[offer]),feasible=int(bool(ok.any())),
              possible=int(ok.any() and not ok[offer]),pair_correct=int((det>0).sum()),
              pair_distinct=int((d[x]!=d[z]).sum()),gap=float(d[offer]-d.min()))
        if ok[offer]:
            best=obs[ok,0].min()
            totals.update(excess=float(obs[offer,0]-best),floor=float(best))
    return dict(totals)


def cycle(net,data,a,epoch,optimizer=None):
    train=optimizer is not None
    net.train(train)
    seed=a.seed+epoch*997
    ids=data.split[0 if train else 1]
    if train:ids=np.random.default_rng(seed).permutation(ids)
    total=Counter()
    scores=torch.full_like(data.ref,float('nan'))
    with torch.set_grad_enabled(train):
        for args,y,excluded,v,sizes,ix in data.batches(ids,a.batch):
            if train:optimizer.zero_grad(set_to_none=True)
            pred,sft=logp(net,args,y,excluded)
            scores[ix]=pred.detach()
            terms=[]
            start=0
            for l in sizes:
                r=slice(start,start+l)
                target=distance(v[r],a.mode)
                if a.mode=='shuffled' and train:
                    rng=np.random.default_rng(a.seed+int(ix[start]))
                    target=target[rng.permutation(l)]
                terms.append(objective(pred[r],sft[r],data.ref[ix[r]],target,a.mode))
                start+=l
            loss=torch.stack(terms).mean()
            require(torch.isfinite(loss),'non-finite loss')
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
            total.update(loss=float(loss.detach())*len(terms),cases=len(terms),
                        tokens=int((y!=END).sum()))
    report=assess(data,scores,0 if train else 1)
    report.update(loss=total['loss']/total['cases'],tokens=total['tokens'])
    if a.mode=='delta' and not train:report['contrast']=assess(data,scores-data.ref,1)
    return report


@torch.no_grad()
def reference(net,data,a):
    net.eval()
    for args,y,bad,v,s,ix in data.batches(range(len(data.members)),a.batch):
        data.ref[ix]=logp(net,args,y,bad)[0]
    return assess(data,data.ref,1)


def train(data,a):
    t=cpu()
    torch.manual_seed(a.seed)
    net,parent=gen.load(a.net)
    require(parent['precision']=='int8' and parent['info']['setup']['modes']==data.head['modes']
        and 0<a.epochs<=30 and 0<a.batch<=128 and 0<a.lr<.01,'training settings')
    if a.mode=='no_evidence':net.spec['view']='root'
    settings={k:v for k,v in vars(a).items() if not isinstance(v,Path) and k not in ('stop','modes')}
    cfg=dict(engine=code(),parent=digest(a.net),data=digest(a.data),options=settings)
    key=sha(raw(cfg))
    dst=a.out/(a.mode+'-'+str(a.seed))
    dst.mkdir(exist_ok=True,parents=True)
    last=dst/'resume.pt'
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.02,foreach=False)
    before=reference(net,data,a)
    print('training',a.mode,key,before,round(cpu()-t,5),flush=True)
    history=[]
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=True)
        require(state['key']==key,'checkpoint mismatch')
        history=state['history']
        net.load_state_dict(state['parameters'])
        opt.load_state_dict(state['optimizer'])
    for epoch in range(1+len(history),a.epochs+1):
        start=cpu()
        wall=time.monotonic()
        lr=a.lr*(.1+.9*math.cos(.5*math.pi*(epoch-1)/a.epochs)**2)
        for g in opt.param_groups:g['lr']=lr
        fit=cycle(net,data,a,epoch,opt)
        cost=cpu()-start
        valid=cycle(net,data,a,epoch)
        history.append(dict(step=epoch,fit=fit,valid=valid,lr=lr,cpu=cpu()-start,train=cost,
             wall=time.monotonic()-wall,peak=resource.getrusage(0).ru_maxrss))
        temp=last.with_suffix('.writing')
        torch.save(dict(key=key,history=history,parameters=net.state_dict(),optimizer=opt.state_dict()),temp)
        os.replace(temp,last)
        print('step',epoch,round(fit['loss'],4),valid['ties'],valid['possible'],
            valid['pair_correct'],round(valid['gap'],4),round(cpu()-start,4),flush=True)
        if a.stop==epoch:return
    info=dict(job=key,setup=parent['info']['setup'],adaptation=cfg,step=a.epochs,
              context='width-selector-coverage')
    h=dump(net,dst/'final.safetensors',info,False)
    k=dump(net,dst/'final.int8.safetensors',info,True)
    net,record=gen.load(dst/'final.int8.safetensors')
    require(record['info']==info and record['precision']=='int8','export')
    result=cycle(net,data,a,a.epochs)
    report=dict(before=before,train=history,run=cfg,fp32=h,int8=k,after=result)
    where=dst/'report.json'
    if where.exists():require(json.loads(where.read_bytes())==report,'changed experiment')
    else:where.write_bytes(raw(report)+b'\n')
    print('final',a.mode,k,result,round(cpu()-t,4),flush=True)


def main(a):
    boot()
    data=Lessons(a.data)
    for mode in a.modes:
        a.mode=mode
        train(data,a)
        if a.stop:return


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','net','out'):p.add_argument(k,type=Path)
    for k,v in dict(epochs=6,lr=.00011,seed=3209,batch=16,stop=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--modes',nargs='+',choices=MODES,default=['direct'])
    main(p.parse_args())

