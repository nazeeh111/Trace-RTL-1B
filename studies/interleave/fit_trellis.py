"""Fit transport energies from matched measurements of self-generated programs.

Development uses only a deterministic set of original synthetic training
parents. This never opens a selection, transfer or processor case. All
arms see the same intervention table. Preserve late designs as measured
outcomes, including those shrinking the graph.
"""
from trellis import (np,torch,nn,F,Path,math,Counter,require,StepCost,export,load,read_examples,
                 sha,raw,cpu,time,resource,random,json,path_rows,predict,witness,dataclass,
                 argparse,CHANNELS,code as architecture)


def code():return sha(Path(__file__).read_bytes()+architecture().encode())


@dataclass
class Lesson:
    cluster:object
    rows:torch.Tensor
    lengths:list
    truth:torch.Tensor
    control:list


def example(q):
    observations=q.labels
    reference=[i for i,r in enumerate(observations) if not r[2]]
    require(len(reference)==2,'missing control')
    lengths=[]
    frames=[]
    truth=[]
    for name,kind,order,area,slack,h,n,steps in observations:
        x=path_rows(q,name,order)
        frames.append(x)
        lengths.append(len(x))
        truth.append([area,slack,n,steps])
    return Lesson(q,torch.from_numpy(np.concatenate(frames)),lengths,
                torch.tensor(truth,dtype=torch.float32),reference)


def batch(model,lessons):
    rows=torch.cat([q.rows for q in lessons])
    lengths=sum((q.lengths for q in lessons),[])
    # Grouped summation without atomic reductions.
    out=model(rows)
    pieces=out.split(lengths)
    average=torch.stack([v.mean(0) for v in pieces])
    return average.split([len(q.lengths) for q in lessons])


def target(q,mode,rng):
    y=q.truth
    if mode=='shuffle':
        # Shuffle area and timing together, preserving the true graph.
        y=y.clone()
        y[:,:2]=y[rng.permutation(len(y)),:2]
    area,slack,cell,depth=y.T
    ref=area[q.control].min()
    shift=(area/ref-1.)*12.
    speed=-slack*2.
    late=(slack<0).float()
    scalar=shift+late+3.*F.relu(.035-slack)
    size=10.*(cell/cell[q.control].min()-1.)
    critical=4.*(depth/depth[q.control].min()-1.)
    if mode=='structure':
        scalar=size+.38*critical
        shift,speed,late=size,critical,(critical>0).float()
    return torch.stack([scalar,shift,speed,late,size,critical],dim=-1)


def paired(x,y):
    a=x[:,None]-x[None,:]
    b=y[:,None]-y[None,:]
    weights=(b.abs()*4).clamp(max=1)
    return (F.smooth_l1_loss(a,b,beta=.35,reduction='none')*weights).mean()


def objective(pred,y,mode):
    energy=pred[:,0]
    oracle=y[:,0]
    if mode=='imitation':return -F.log_softmax(-energy,0)[oracle.argmin()]
    prices=F.smooth_l1_loss(pred[:,[0,1,2,4,5]],y[:,[0,1,2,4,5]],beta=.35)
    risk=F.binary_cross_entropy_with_logits(pred[:,3],y[:,3])
    scale=.41
    selection=-(F.log_softmax(-energy/scale,0)*F.softmax(-oracle/scale,0)).sum()
    return (prices+.38*risk+.27*paired(energy,oracle)+.18*paired(pred[:,2],y[:,2])
                     +.13*paired(pred[:,1],y[:,1])+.31*selection)


def train(net,opt,tr,a,j):
    net.train()
    keys=list(range(len(tr)))
    rng=np.random.default_rng(14388*a.seed+j)
    rng.shuffle(keys)
    val=[]
    for i in range(0,len(keys),a.batch):
        obs=[tr[k] for k in keys[i:i+a.batch]]
        opt.zero_grad(set_to_none=True)
        out=batch(net,obs)
        terms=[objective(p,target(q,a.loss,rng),a.loss) for q,p in zip(obs,out,strict=True)]
        loss=torch.stack(terms).mean()
        require(torch.isfinite(loss).item(),'nonfinite loss')
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        val.extend(float(v.detach()) for v in terms)
    return math.fsum(val)/len(val)


@torch.inference_mode()
def assess(net,te,open_loop=False):
    """Separate observed-tournament ranking from decisions in the full space."""
    net.eval()
    z=Counter()
    for q in te:
        p=batch(net,[q])[0]
        require(torch.isfinite(p).all(),'bad validation')
        oracle=target(q,'joint',None)[:,0]
        decision=int(p[:,0].argmin())
        z.update(n=1,regret=float(oracle[decision]-oracle.min()),top=int(oracle[decision]==oracle.min()))
        selected=q.truth[decision]
        controls=[float(q.truth[i,0]) for i in q.control if q.truth[i,1]>=0]
        if controls:
            z['priced']+=1
            if selected[1]>=0:
                diff=100.*(1.-float(selected[0])/min(controls))
                z['beats']+=int(diff>0)
                z['gain']+=max(0.,diff)
                z['signed']+=diff
        z['late']+=int(selected[1]<0)
        z['parallel']+=int(decision in q.control)
        if open_loop:
            got,total=predict(net,q.cluster,q.cluster.main,3)
            z.update(total)
            z['inserted']+=int(bool(got[0].order))
            z['mixed']+=int(len(set(got[0].order))>1)
            z['novel']+=int(not any(r[0]==got[0].net and r[2]==got[0].order for r in q.cluster.labels))
    return dict(z)


def summary(m):
    return [round(m.get(k,0)/m['n'],4) for k in
           ('top','regret','parallel','late','beats','gain','signed','inserted','mixed','novel')]


def run(a):
    start=cpu()
    wall=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    require(a.n>=6 and a.epochs>0 and a.batch>0 and 0<=a.until<=a.epochs,'invalid settings')
    cases=witness()
    deck,info=read_examples(a.book,a.ledger,a.extra,a.n)
    tr=[example(q) for i,q in deck if i%6!=3]
    te=[example(q) for i,q in deck if i%6==3]
    require(tr and te,'no parents')
    params={k:v for k,v in vars(a).items() if k not in ('book','out','ledger','extra','until')}
    protocol=dict(code=code(),data=info,settings=params,split=[len(tr),len(te)],enumerated=cases)
    identity=sha(raw(protocol))
    print(identity,info['measured'],len(tr),len(te),flush=True)
    net=StepCost(tr[0].cluster.dimensions(),a.width,a.mode)
    net.calibrate(torch.cat([q.rows for q in tr]))
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.015)
    directory=a.out
    directory.mkdir(exist_ok=True,parents=True)
    state=directory/'state.pt'
    history=[]
    best=float('inf')
    if state.exists():
        d=torch.load(state,map_location='cpu',weights_only=True)
        require(d['signature']==identity,'different data or recipe')
        net.load_state_dict(d['net'])
        opt.load_state_dict(d['opt'])
        history=d['history']
        best=d['best']
        print('resume',len(history),flush=True)
    else:
        export(directory/'initial.safetensors',net,dict(protocol,epoch=0))
    for j in range(len(history),a.until or a.epochs):
        t=cpu()
        loss=train(net,opt,tr,a,j)
        report=assess(net,te)
        item=dict(epoch=j+1,loss=loss,validation=report,cpu=cpu()-t)
        history.append(item)
        score=report['regret']+.25*report.get('late',0)
        if score<best:
            best=score
            export(directory/'best.safetensors',net,dict(protocol,epoch=j+1))
        print(j,round(loss,5),summary(report)[:7],round(cpu()-t,3),flush=True)
        tmp=state.with_suffix('.pending')
        torch.save(dict(signature=identity,net=net.state_dict(),opt=opt.state_dict(),
                        best=best,history=history),tmp)
        tmp.replace(state)
    if len(history)!=a.epochs:return
    export(directory/'last.safetensors',net,dict(protocol,epoch=a.epochs))
    bestnet,metadata=load(directory/'best.safetensors')
    require(raw({k:v for k,v in metadata['training'].items() if k!='epoch'})==raw(protocol),'stale best')
    export(directory/'int8.safetensors',bestnet,metadata['training'],'int8')
    validation={}
    for label in ('initial','last','best','int8'):
        actor,meta=load(directory/(label+'.safetensors'))
        validation[label]=assess(actor,te,True)
        print(label,meta['training']['epoch'],summary(validation[label]),flush=True)
    result=dict(protocol=protocol,history=history,valid=validation,parameters=sum(x.numel() for x in net.parameters()),
                 cpu=cpu()-start,wall=time.monotonic()-wall,peak=resource.getrusage(0).ru_maxrss,
                 epochs_cpu=math.fsum(v['cpu'] for v in history))
    (directory/'metrics.json').write_bytes(raw(result)+b'\n')
    print('done',result['cpu'],result['epochs_cpu'],result['parameters'],result['peak'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('out','book','ledger'):p.add_argument(k,type=Path)
    p.add_argument('--extra',type=Path)
    p.add_argument('--mode',choices=['joint','local','prior'],default='joint')
    p.add_argument('--loss',choices=['joint','imitation','structure','shuffle'],default='joint')
    for k,v in dict(n=96,width=96,epochs=24,seed=10173,lr=.0025,batch=8,until=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())

