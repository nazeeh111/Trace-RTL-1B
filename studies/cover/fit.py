"""Fit a parallel program generator. Restore only locally created training state."""
from generative import Policy,torch,F,prepare,cat,objective,recover,infer
from actions import HERE,check,cpu,sys,np,digest,Path
from safetensors.torch import save_file,load_file
import sqlite3,time,resource,json,os,hashlib,math,argparse,random
from collections import Counter

def identity():
    return {s:digest(HERE/s) for s in ['fit.py','generative.py','lessons.py','actions.py','cost.py','reprice.cpp']}

def examples(path,stop=1200,kind='train'):
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
        config=json.loads(db.execute('select value from config where id=0').fetchone()[0])
        for k,v in config['algorithm'].items():check(identity()[k]==v,'changed teacher')
        if kind=='train':
            n=db.execute('select count(*) from derived where seed<?',(stop,)).fetchone()[0]
            check(n>=stop*.70,'teacher collection incomplete')
        rows=db.execute('select seed,root,example from derived where fold=? and seed<? order by seed',(kind,stop)).fetchall()
        if kind=='train':
            check(db.execute('select max(seed) from derived where seed<?',(stop,)).fetchone()[0]>=stop-4,'unfinished fold')
    return rows,config

def checkpoint_weights(model,path,metadata):
    dest=path.with_suffix('.stage')
    save_file(dict(model.state_dict()),str(dest),metadata={'config':json.dumps(metadata,sort_keys=True)})
    dest.replace(path)

def read_model(path):
    from safetensors import safe_open
    with safe_open(path,framework='pt') as fp:
        config=json.loads(fp.metadata()['config'])
    model=Policy(**config['arch'])
    model.load_state_dict(load_file(path),strict=True)
    return model.eval()

def split(rows):
    # Tune only on a subset of source parents in the original training
    # partition. Do not consult blend or mix before freezing checkpoints.
    def dev(root):return int(hashlib.sha256(root.encode()).hexdigest()[:6],16)%8==1
    return ([r for r in rows if not dev(r[1])],[r for r in rows if dev(r[1])])

def perturb(s,rng,augment):
    if not augment:return s.seed
    kind=rng.integers(10)
    if kind<3:return s.seed
    if kind<6:return s.greedy
    if kind<8:
        return s.update(s.greedy,2,power=rng.uniform(.4,1.3))[1]
    plan=s.goal if kind==8 else s.greedy
    penalty=rng.standard_normal(s.a.count)*rng.uniform(.75,2.)
    return s.update(plan,1 if rng.integers(2) else -1,penalty)[1]

def groups(rows,seed,cap,augment,prices):
    rng=np.random.default_rng(seed)
    current=[];used=0
    for idx in rng.permutation(len(rows)):
        s=recover(rows[idx][2])
        if current and used+s.a.count>cap:
            yield cat(current,True)
            current=[];used=0
        current.append(prepare(s,perturb(s,rng,augment),True,prices)[0])
        used+=s.a.count
    if current:yield cat(current,True)

@torch.inference_mode()
def validate(model,rows):
    model.eval()
    total=Counter()
    for seed,root,blob in rows:
        s=recover(blob)
        seed_cost=s.update(s.seed)[0];baseline=s.update(s.greedy)[0];target=s.update(s.goal)[0]
        out,_,_=infer(model,s,s.seed)
        direct=s.update(out)[0]
        result,plan=s.descend(out)
        total.update(seed=seed_cost,analytic=baseline,teacher=target,prediction=direct,
                     after_sweep=result,wins=int(result<baseline),losses=int(result>baseline))
    return dict(total)

def run(a):
    started=time.monotonic();t=cpu()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    folder=a.out
    folder.mkdir(parents=True,exist_ok=True)
    rows,teacher=examples(a.data,a.stop)
    stamp=hashlib.sha256()
    for i,root,blob in rows:
        stamp.update(str(i).encode());stamp.update(root.encode());stamp.update(blob)
    fit,dev=split(rows)
    check(fit and dev,'empty fold')
    arch=dict(h=a.width,steps=a.steps,model=a.model)
    config=dict(arch=arch,seed=a.seed,cap=a.batch,augment=not a.static,teacher=teacher,
                data=stamp.hexdigest(),software=identity(),epochs=a.epochs,lr=a.lr,
                train_cases=len(fit),dev_cases=len(dev),stop=a.stop,ratio=a.ratio)
    net=Policy(**arch)
    meta=dict(arch=arch,training=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest())
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.006,foreach=False)
    state=folder/'progress.pt'
    params=sum(x.numel() for x in net.parameters())
    epoch=0;history=[];trained=0;oldcpu=oldwall=0.;best=None
    if state.exists():
        saved=torch.load(state,map_location='cpu',weights_only=True)
        check(saved['config']==config,'checkpoint mismatch')
        net.load_state_dict(saved['net']);opt.load_state_dict(saved['optimizer'])
        epoch=saved['epoch'];oldcpu=saved['cpu'];oldwall=saved['wall']
        best=saved['best'];history=saved['history'];trained=saved['trained']
        print('recovered',epoch,trained,flush=True)
    else:
        checkpoint_weights(net,folder/'initial.safetensors',meta)
        (folder/'config.json').write_text(json.dumps(config,sort_keys=True,indent=2)+'\n')
    print('model',a.model,'params',params,'train',len(fit),'tune',len(dev),flush=True)
    while epoch<a.epochs:
        net.train()
        start=cpu();parts=[]
        lr=a.lr*(.12+.88*math.cos(.5*math.pi*epoch/a.epochs)**2)
        for group in opt.param_groups:group['lr']=lr
        for j,b in enumerate(groups(fit,a.seed+831*epoch,a.batch,not a.static,net.mode!='no-cost')):
            opt.zero_grad(set_to_none=True)
            loss,scores=objective(*net(b),b,a.ratio)
            check(torch.isfinite(loss).item(),'nonfinite fitting loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            trained+=len(b.x)
            parts.append(scores)
            if (j+1)%64==0:print('step',epoch+1,j+1,trained,round(loss.item(),5),round(cpu()-start,3),flush=True)
        sec=cpu()-start
        score=validate(net,dev)
        t1,t2,correct,all_actions,novel,changed=torch.stack(parts).sum(0).tolist()
        epoch+=1
        stat=dict(epoch=epoch,lr=lr,fit_cpu=sec,tune_cpu=cpu()-start-sec,
                  loss=t1/len(parts),occupancy=t2/len(parts),hit=correct/all_actions,
                  changed=novel/max(changed,1),dev=score)
        history.append(stat)
        metric=(score['after_sweep'],score['prediction'])
        if best is None or metric<best[0]:
            best=(metric,epoch)
            checkpoint_weights(net,folder/'best.safetensors',dict(meta,epoch=epoch))
        elapsed=oldcpu+cpu()-t;wall=oldwall+time.monotonic()-started
        temp=folder/'progress.next'
        torch.save(dict(epoch=epoch,config=config,net=net.state_dict(),optimizer=opt.state_dict(),
                        cpu=elapsed,wall=wall,best=best,trained=trained,history=history),temp)
        temp.replace(state)
        print('epoch',epoch,trained,round(stat['loss'],4),round(stat['changed'],4),score,
              round(elapsed,2),round(wall,2),flush=True)
        if a.pause==epoch:return
    checkpoint_weights(net,folder/'final.safetensors',dict(meta,epoch=epoch))
    final=read_model(folder/'best.safetensors')
    check(validate(final,dev)==history[best[1]-1]['dev'],'export changed')
    report=dict(config=config,params=params,best_epoch=best[1],history=history,actions=trained,
                peak_kib=resource.getrusage(0).ru_maxrss,cpu=oldcpu+cpu()-t,
                elapsed_wall=oldwall+time.monotonic()-started,gpu_seconds=0,
                weights={s.stem:digest(s) for s in folder.glob('*.safetensors')})
    (folder/'fit.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print('verified',best[1],report['peak_kib'],round(report['cpu'],3),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--model',default='graph')
    for key,default in [('width',32),('steps',3),('epochs',12),('seed',643),('stop',1200),
                        ('batch',12000),('pause',-1)]:p.add_argument('--'+key,type=int,default=default)
    p.add_argument('--lr',type=float,default=.0025)
    p.add_argument('--ratio',type=float,default=3.)
    p.add_argument('--static',action='store_true')
    run(p.parse_args())
