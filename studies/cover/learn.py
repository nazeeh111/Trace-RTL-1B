"""Compare imitation, differentiable global cost and their combination."""
from fit import (Policy,torch,np,cpu,time,resource,prepare,cat,objective,recover,infer,
                 read_model,checkpoint_weights,perturb,identity,check,HERE,digest,split,Path)
from compare import corpus
from demand import price
import argparse
import hashlib
import math
import json
from collections import Counter


def stamp(rows):
    h=hashlib.sha256()
    for key,root,blob in rows:
        h.update(str(key).encode())
        h.update(root.encode())
        h.update(hashlib.sha256(blob).digest())
    return h.hexdigest()


def batches(rows,epoch,a):
    rng=np.random.default_rng(a.seed+831*epoch)
    parts=[]
    schedules=[]
    used=0
    for ix in rng.permutation(len(rows)):
        s=recover(rows[ix][2])
        if parts and used+s.a.count>a.batch:
            yield cat(parts,a.objective!='area'),schedules
            parts=[]
            schedules=[]
            used=0
        # Pure area training never reads the best program, greedy
        # trajectories, their prices, or their auxiliary labels.
        plan=s.seed if a.objective=='area' else perturb(s,rng,not a.static)
        x,value=prepare(s,plan,a.objective!='area',a.model!='no-cost')
        parts.append(x)
        schedules.append((s,value))
        used+=s.a.count
    if parts:yield cat(parts,a.objective!='area'),schedules


@torch.inference_mode()
def validate(net,rows):
    total=Counter()
    net.eval()
    for _,_,blob in rows:
        s=recover(blob)
        seed=s.update(s.seed)[0]
        direct=infer(net,s,s.seed)[0]
        raw=s.update(direct)[0]
        baseline=s.descend(s.seed)[0]
        score=s.descend(direct)[0]
        total.update(original=seed,baseline=baseline,emission=raw,cleanup=score,
                     win=int(score<baseline),lose=int(score>baseline),first=int(raw<baseline))
    return dict(total)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    begin=cpu()
    start=time.monotonic()
    rows,teacher=corpus(a.data,'train',a.stop)
    fit,dev=split(rows)
    check(len(fit)>0 and len(dev)>0 and max(r[0] for r in rows)>=a.stop-10,'incomplete collection')
    arch=dict(h=a.width,steps=a.steps,model=a.model)
    code=dict(identity(),**{s:digest(HERE/s) for s in ('learn.py','compare.py','demand.cpp','demand.py')})
    config=dict(arch=arch,teacher=teacher,software=code,train=stamp(fit),validation=stamp(dev),
                n_fit=len(fit),n_dev=len(dev),
                schedule={k:v for k,v in vars(a).items() if k not in ('data','out','pause')})
    ident=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    meta=dict(arch=arch,training=ident)
    net=Policy(**arch)
    parameters=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.006,foreach=False)
    a.out.mkdir(parents=True,exist_ok=True)
    state=a.out/'progress.pt'
    best=None
    direct=None
    history=[]
    before=wall=0.
    if state.is_file():
        frozen=torch.load(state,map_location='cpu',weights_only=True)
        check(frozen['config']==config,'checkpoint configuration')
        opt.load_state_dict(frozen['optimizer'])
        net.load_state_dict(frozen['net'])
        history=frozen['history']
        best=frozen['best']
        direct=frozen['direct']
        before=frozen['cpu']
        wall=frozen['wall']
        print('recovered',len(history),flush=True)
    else:
        checkpoint_weights(net,a.out/'initial.safetensors',meta)
        (a.out/'config.json').write_text(json.dumps(config,indent=2,sort_keys=True)+'\n')
    print('policy',ident,parameters,len(fit),len(dev),flush=True)
    for epoch in range(len(history),a.epochs):
        t=cpu()
        net.train()
        fraction=epoch/max(1,a.epochs-1)
        lr=a.lr*(.12+.88*math.cos(.5*math.pi*epoch/a.epochs)**2)
        for group in opt.param_groups:group['lr']=lr
        temp=1.-fraction*(1.-a.temp)
        weight=a.alpha*min(1.,(epoch+1)/3) if a.objective=='mixed' else 1.
        actions=0
        summary=[]
        for ix,(batch,schedules) in enumerate(batches(fit,epoch,a),1):
            opt.zero_grad(set_to_none=True)
            scores,aux=net(batch)
            ce=scores.new_zeros(())
            area=ce
            if a.objective!='area':
                ce,_=objective(scores,aux,batch,a.ratio)
            if a.objective!='imitation':
                area=price(scores,schedules,temp)
            loss=ce+weight*(area-1.)
            # Keep reported loss of pure imitation comparable across runs.
            if a.objective=='imitation':loss=ce
            check(torch.isfinite(loss).item(),'nonfinite loss')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            actions+=len(scores)
            summary.append([loss.item(),area.item(),ce.item(),norm.item()])
            if ix%64==0:print('batch',epoch+1,ix,actions,round(loss.item(),6),round(cpu()-t,2),flush=True)
        elapsed=cpu()-t
        score=validate(net,dev)
        loss,area,ce,norm=np.mean(summary,axis=0).tolist()
        history.append(dict(epoch=epoch+1,cpu=elapsed,validation_cpu=cpu()-t-elapsed,actions=actions,
                            updates=len(summary),loss=loss,soft_price=area,imitation=ce,gradient=norm,
                            temperature=temp,weight=weight,lr=lr,dev=score))
        rank=score['cleanup'],score['emission']
        if best is None or rank<best[0]:
            best=rank,epoch+1
            checkpoint_weights(net,a.out/'best.safetensors',dict(meta,epoch=epoch+1))
        if direct is None or rank[::-1]<direct[0]:
            direct=rank[::-1],epoch+1
            checkpoint_weights(net,a.out/'direct.safetensors',dict(meta,epoch=epoch+1))
        tmp=state.with_suffix('.partial')
        torch.save(dict(config=config,net=net.state_dict(),optimizer=opt.state_dict(),best=best,direct=direct,
                        history=history,cpu=before+cpu()-begin,wall=wall+time.monotonic()-start),tmp)
        tmp.replace(state)
        print('epoch',epoch+1,actions,round(loss,5),round(area,5),score,round(elapsed,3),flush=True)
        if a.pause==epoch+1:return
    checkpoint_weights(net,a.out/'final.safetensors',dict(meta,epoch=len(history)))
    for key,step in [('best',best[1]),('direct',direct[1])]:
        model=read_model(a.out/(key+'.safetensors'))
        check(validate(model,dev)==history[step-1]['dev'],'checkpoint changed on export')
    report=dict(config=config,params=parameters,history=history,best_epoch=best[1],direct_epoch=direct[1],
                cpu=before+cpu()-begin,wall=wall+time.monotonic()-start,gpu_seconds=0,
                actions=sum(s['actions'] for s in history),peak_kib=resource.getrusage(0).ru_maxrss,
                weights={f.stem:digest(f) for f in sorted(a.out.glob('*.safetensors'))})
    (a.out/'fit.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print('verified',best[1],direct[1],report['peak_kib'],round(report['cpu'],2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('data','out'):p.add_argument(key,type=Path)
    p.add_argument('--model',choices=('graph','no-cost','independent'),default='graph')
    p.add_argument('--objective',choices=('imitation','area','mixed'),default='mixed')
    for name,value in dict(seed=643,width=32,steps=3,epochs=12,batch=12000,pause=-1,stop=1200,
                           ratio=3.,temp=.55,alpha=6.,lr=.0025).items():
        p.add_argument('--'+name,type=type(value),default=value)
    p.add_argument('--static',action='store_true')
    run(p.parse_args())
