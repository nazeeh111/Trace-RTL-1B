"""Matched supervision of gate choice and operand retirement."""
from retirement import (code as model_code,Model,save,restore,Counter,Path,tensor,torch,F,check,np,sha,json,time)
from survival import stream,code as data_code
from package import sha as file_sha
from collections import defaultdict
import random
import argparse
import math
import resource
import hashlib


def code():
    return sha(Path(__file__).read_bytes()+(model_code()+data_code()).encode())


def read(path,limit):
    records=[defaultdict(list),defaultdict(list)]
    counts=[Counter(),Counter()]
    parents=[set(),set()]
    seen=set()
    sig=hashlib.sha256()
    for key,tag,seed,t,exact,q,d,r in stream(path,limit):
        val=int(int(sha(('outer-partition-'+str(seed)).encode())[:8],16)%10==3)
        parents[val].add(seed)
        check(key not in seen,'duplicate')
        seen.add(key)
        n=len(q.inputs)
        records[val][n].append((q,d,r))
        counts[val].update(rows=1,available=len(r),primary=int(t==0),optimal=exact,
                             survive=int(all(z%4 for z in r)),wide=int(n>8))
        sig.update(repr((key,tag,seed,t,exact,q,d,r,val)).encode())
    check(parents[0].isdisjoint(parents[1]) and all(parents),'split')
    return (*records,dict(groups=list(map(len,parents)),counts=list(map(dict,counts)),data=sig.hexdigest()))


def blocks(records,batch,seed=None):
    order=[]
    rng=random.Random(seed)
    for n,rows in sorted(records.items()):
        keys=list(range(len(rows)))
        if seed is not None:rng.shuffle(keys)
        order.extend((n,keys[k:k+batch]) for k in range(0,len(keys),batch))
    if seed is not None:rng.shuffle(order)
    for n,idx in order:
        cases=[records[n][j] for j in idx]
        x,r=tensor([(q.inputs,q) for q,_,_ in cases])
        mask=np.zeros(r.shape[:3],dtype=bool)
        for row,(_,d,target) in zip(mask,cases,strict=True):
            row.reshape(-1)[target]=True
        y=torch.from_numpy(mask)
        check(bool((r[:,:,:,0][y]==1).all()),'unavailable label')
        yield n,x,r,y,torch.tensor([d for _,d,_ in cases])


def calibrate(net,records,seed):
    z=torch.zeros_like(net.mu,dtype=torch.float64)
    v=torch.zeros_like(z)
    rows=0
    for _,x,*rest in blocks(records,96,seed):
        t=x.double().flatten(0,1)
        z+=t.sum(0)
        v+=t.square().sum(0)
        rows+=len(t)
        if rows>=131072:break
    net.mu.copy_(z/rows)
    net.sd.copy_((v/rows-(z/rows).square()).clamp_min(.01).sqrt())


def distribution(logits,choices):
    size=choices.sum(dim=-1)
    weight=-(logits*choices).sum(dim=-1)/size-size.float().log()
    mass=-logits.masked_fill(~choices,-torch.inf).logsumexp(-1)
    return .75*mass+.25*weight


def objective(z,s,d,r,target,depth,retirement):
    active=target.any(2)
    instruction=distribution(z.log_softmax(1),active)
    loguse=s.masked_fill(r[:,:,:,0]==0,-1.e4).log_softmax(2)
    moves=target.sum(2).clamp_min(1)
    use=(-(loguse*target).sum(2)/moves-moves.float().log()).sum(1)/active.sum(1)
    duration=F.cross_entropy(d,depth,reduction='none')
    loss=instruction+retirement*use+.15*duration
    return loss.mean(),dict(rows=len(z),instruction=float(instruction.detach().sum()),
              retention=float(use.detach().sum()),length=float(duration.detach().sum()))


@torch.inference_mode()
def evaluate(net,records):
    net.eval()
    stats=Counter()
    for n,x,r,target,depth in blocks(records,96):
        z,h,d=net(n,x,r)
        check(torch.isfinite(z).all() and torch.isfinite(h).all() and torch.isfinite(d).all(),'scores')
        ok=r[:,:,:,0]==1
        joint=z.log_softmax(1)[:,:,None]+h.masked_fill(~ok,-1.e4).log_softmax(2)
        index=torch.arange(len(z))
        gate=z.argmax(1)
        goal=target.any(2)
        keep=joint.flatten(1).argmax(1)
        conditional=ok.to(torch.int8).argmax(2)
        hit=target.flatten(1)[index,keep]
        required=~target[:,:,0].any(1)
        stats.update(rows=len(z),gate=int(goal[index,gate].sum()),joint=int(hit.sum()),
                 available=int((goal[index,gate]).sum()),drop=int(target[index,gate,conditional[index,gate]].sum()),
                 retained=int(required.sum()),hard=int((hit&required).sum()),length=int((d.argmax(1)==depth).sum()),
                 joint_nll=-float(joint.masked_fill(~target,-torch.inf).flatten(1).logsumexp(1).sum()),
                 gate_nll=-float(z.log_softmax(1).masked_fill(~goal,-torch.inf).logsumexp(1).sum()))
    return dict(stats)


def run(a):
    start=time.process_time()
    w=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    check(a.epochs>0 and 1<=a.batch<=256 and 0<a.lr<.1 and 0<=a.retirement<=2,'parameters')
    fit,dev,info=read(a.data,a.limit)
    net=Model(a.width,a.mode)
    flags={k:v for k,v in vars(a).items() if k not in ('out','until','data')}
    meta=dict(data=info,recipe=flags,parameters=sum(t.numel() for t in net.parameters()),
              code=code(),torch=str(torch.__version__))
    print('plan',meta['parameters'],info)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01)
    out=a.out
    out.mkdir(exist_ok=True,parents=True)
    state=out/'resume.pt'
    if state.exists():
        z=torch.load(state,weights_only=True,map_location='cpu')
        check(z['meta']==meta,'training conditions changed')
        net.load_state_dict(z['net']);opt.load_state_dict(z['opt'])
        book=z['book']
        print('resumed',book['steps'])
    else:
        calibrate(net,fit,a.seed)
        save(out/'initial.safetensors',net,dict(meta,epoch=0))
        book=dict(cpu=0.,wall=0.,gpu_seconds=0,peak_kib=0,history=[],steps=0,best=None,initial=evaluate(net,dev))
    cpu0=book['cpu']
    wall0=book['wall']
    def tick():
        book.update(cpu=cpu0+time.process_time()-start,wall=wall0+time.monotonic()-w,
              peak_kib=max(book['peak_kib'],resource.getrusage(0).ru_maxrss))
    for j in range(len(book['history']),a.epochs):
        net.train()
        count=Counter()
        for n,x,r,y,d in blocks(fit,a.batch,a.seed+j):
            k=(j+count['rows']/info['counts'][0]['rows'])/a.epochs
            rate=a.lr*(.08+.92*math.cos(.5*math.pi*k)**2)*min(1.,(book['steps']+1)/25)
            for g in opt.param_groups:g['lr']=rate
            opt.zero_grad(set_to_none=True)
            loss,stats=objective(*net(n,x,r),r,y,d,a.retirement)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            book['steps']+=1
            count.update(stats)
        validation=evaluate(net,dev)
        check([count['rows'],validation['rows']]==[q['rows'] for q in info['counts']],'missing evaluations')
        key=(validation['joint'] if a.retirement else validation['drop'],
             validation['gate'],-validation['gate_nll'])
        if book['best'] is None or key>book['best'][0]:
            book['best']=(key,j+1)
            save(out/'best.safetensors',net,dict(meta,epoch=j+1))
        book['history'].append(dict(epoch=j+1,train=dict(count),dev=validation))
        tick()
        tmp=out/'resume.tmp'
        torch.save(dict(meta=meta,net=net.state_dict(),opt=opt.state_dict(),book=book),tmp)
        tmp.replace(state)
        print('epoch',j+1,*[validation[k] for k in ('rows','gate','drop','joint','retained','hard')],
                       round(book['cpu'],2),book['peak_kib'])
        if a.until==j+1:return
    save(out/'final.safetensors',net,dict(meta,epoch=a.epochs))
    best,info=restore(out/'best.safetensors')
    check(evaluate(best,dev)==book['history'][book['best'][1]-1]['dev'],'export')
    save(out/'int8.safetensors',best,info['meta'],True)
    quantized,_=restore(out/'int8.safetensors')
    book.update(quantized=evaluate(quantized,dev),
                weights={p.stem:file_sha(p) for p in sorted(out.glob('*.safetensors'))})
    tick()
    part=out/'report.tmp'
    part.write_text(json.dumps(dict(meta=meta,**book),sort_keys=True,allow_nan=False)+'\n')
    part.replace(out/'report.json')
    print('selected',book['best'],book['quantized']['joint'],round(book['cpu'],2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','out'):p.add_argument(k,type=Path)
    p.add_argument('--mode',choices=['local','wire'],default='wire')
    for k,v in dict(seed=961,lr=.003,width=32,limit=11520,epochs=12,batch=64,retirement=.55,until=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
