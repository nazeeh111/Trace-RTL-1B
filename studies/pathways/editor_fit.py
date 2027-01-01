"""Offline supervised credit assignment for joint two-wire edits.

Only fit trajectories supply costs. No policy iteration. The target
for an intermediate program includes its immediate price and all
recorded successors. Scores from fitted trees are training diagnostics.
Unseen edits are evaluated by a different command.
"""
from learn import bytes_model,export,Path,torch,sha,raw,cpu,freeze,json,resource,check
from gate_writer import GateWriter,TREATMENTS,loss,action_score,np,NEG
from action_data import load
from safetensors.torch import load_file
from safetensors import safe_open
import action_data,gate_writer,learn
import argparse,math,time


KIND='pair-writer-1'
SEEDS=(10861,17239,34511)
INPUTS=('nodes','link','holes','pair','access','labels','steps')


def code():
    return sha(Path(__file__).read_bytes()+(gate_writer.code()+action_data.code()+
            learn.code()).encode())


def load_data(folder):
    manifest=(folder/'manifest.json').read_bytes()
    obj=json.loads(manifest)
    stamp=obj['header']
    check(stamp['engine']==action_data.code(),'changed state builder')
    columns={}
    keys=[]
    for f,h in sorted(obj['files'].items()):
        path=folder/f
        check(f==f'block-{len(keys)//stamp["block"]:05d}.npz' and
              not path.is_symlink() and sha(path.read_bytes())==h,'different state bundle')
        arrays,m=load(path)
        check(m['config']==stamp,'different partition')
        keys.extend([x[0] for x in m['questions']])
        for k,y in arrays.items():columns.setdefault(k,[]).append(y)
    check(len(keys)==len(set(keys))==stamp['size'],'state partition')
    data={k:torch.from_numpy(np.concatenate(group)) for k,group in columns.items()}
    check(len(data['base'])==obj['counts']['examples']>0,'empty set')
    return data,sha(manifest),stamp,set(keys)


def prepare(dataset,indices):
    args=[]
    for name in INPUTS:
        y=dataset[name].index_select(0,indices)
        args.append(y.long() if name in ('holes','steps','labels') else y.float())
    return args


def permutation(labels,rng):
    v=labels>=0
    scores=torch.rand(labels.shape,generator=rng).masked_fill(~v,2.)
    order=scores.argsort(dim=1,stable=True)
    check(torch.equal(v,v.gather(1,order)),'shuffled padding')
    return order


def summary(matrix):
    x=matrix.double().sum(0).tolist()
    check(x[0]>0 and all(math.isfinite(z) for z in x),'empty or invalid score')
    return dict(n=int(x[0]),loss=x[1]/x[0],first=x[2]/x[0],future=x[3]/x[0],
                direct_best=x[4]/x[0],future_best=x[5]/x[0],location=x[6]/x[0],
                exact=x[7]/x[0],non_ties=int(x[8]),order=x[9]/max(x[8],1.),
                retained=x[10]/x[0],oracle=x[11]/x[0])


def grade(net,group,idx,mode,shuffle):
    args=prepare(group,idx)
    output=net(*args)
    return loss(output,*args[-2:],group['utility'][idx],group['base'][idx],
                mode,shuffle[idx])


@torch.inference_mode()
def diagnostics(model,group,batch,mode,shuffle):
    model.eval()
    values=torch.cat([grade(model,group,k,mode,shuffle)[1]
            for k in torch.arange(len(group['base'])).split(batch)])
    return dict(all=summary(values),root=summary(values[group['level']==0]))


def shuffle_for(group,seed):
    return permutation(group['labels'],torch.Generator().manual_seed(seed+293))


def restore(file):
    with safe_open(file,framework='pt') as f:
        cfg=json.loads(f.metadata()['description'])
    check(cfg['kind']==KIND and cfg['engine']==code() and
          cfg['format'] in ('fp32','int8') and cfg['spec']['mode']==cfg['config']['mode'],
          'incompatible writer')
    net=GateWriter(**cfg['spec'])
    if cfg['format']=='int8':net=bytes_model(net)
    state=load_file(file)
    baseline=net.state_dict()
    check(set(state)==set(baseline) and all(state[k].shape==v.shape and
          state[k].dtype==v.dtype and torch.isfinite(state[k]).all() for k,v in baseline.items())
          and all((t>0).all() for k,t in state.items() if k.endswith('.s')),'weight format')
    net.load_state_dict(state,strict=True)
    return net.eval(),cfg


def atomic(path,z):
    tmp=path.with_suffix('.writing')
    tmp.write_bytes(raw(z)+b'\n')
    tmp.replace(path)


def train(a,group,manifest,header,mode,seed):
    check(header['source']['fold']=='fit','training fold only')
    start=cpu()
    wall=time.monotonic()
    torch.manual_seed(seed)
    model=GateWriter(a.width,a.layers,mode)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01,foreach=False)
    n=len(group['base'])
    h=dict(seed=seed,mode=mode,corpus=manifest,examples=n,lr=a.lr,batch=a.batch,
            epochs=a.epochs,smoke=a.smoke,torch=str(torch.__version__))
    meta=dict(engine=code(),kind=KIND,spec=model.spec,config=h)
    tag=sha(raw(meta))
    path=a.out/(mode+'-'+str(seed))
    path.mkdir(parents=True,exist_ok=True)
    state=path/'recover.pt'
    initial=path/'initial.safetensors'
    shuffle=shuffle_for(group,seed)
    if (path/'training.json').is_file():
        saved=json.loads((path/'training.json').read_bytes())
        check(saved['tag']==tag and all(sha((path/k).read_bytes())==v for k,v in
              saved['files'].items()),'incompatible completed run')
        print('checked',mode,seed,tag,flush=True)
        return True
    trace=dict(updates=0,history=[],examined=0)
    if state.is_file():
        loaded=torch.load(state,map_location='cpu',weights_only=True)
        check(loaded['tag']==tag and loaded['initial']==sha(initial.read_bytes()),'recovery')
        model.load_state_dict(loaded['model'])
        opt.load_state_dict(loaded['opt'])
        trace=loaded['trace']
    else:
        check(not initial.exists(),'missing checkpoint')
        export(initial,model,{**meta,'format':'fp32','epoch':0})
    def save():
        tmp=state.with_suffix('.new')
        torch.save(dict(tag=tag,model=model.state_dict(),opt=opt.state_dict(),trace=trace,
                        initial=sha(initial.read_bytes())),tmp)
        tmp.replace(state)
    save()
    nb=math.ceil(n/a.batch)
    total=nb*a.epochs
    print('begin',mode,seed,n,total,trace['updates'],sum(x.numel() for x in model.parameters()),
          tag,flush=True)
    for epoch in range(trace['updates']//nb,a.epochs):
        ids=torch.randperm(n,generator=torch.Generator().manual_seed(seed+epoch+8191))
        model.train()
        for j,idx in enumerate(ids.split(a.batch)):
            if epoch*nb+j<trace['updates']:continue
            check(epoch*nb+j==trace['updates'],'step index')
            lr=a.lr*(.2+.4*(1+math.cos(math.pi*trace['updates']/total)))
            for g in opt.param_groups:g['lr']=lr
            opt.zero_grad(set_to_none=True)
            cost,stats=grade(model,group,idx,mode,shuffle)
            cost.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            trace['examined']+=len(idx)
            trace['updates']+=1
            if trace['updates']%150==0 or trace['updates']==a.pause:
                print('update',mode,seed,trace['updates'],trace['examined'],
                    round(cost.item(),3),round(norm.item(),3),round(cpu()-start,3),flush=True)
                save()
                if trace['updates']==a.pause:return False
        check(trace['examined']==n*(epoch+1),'epoch coverage')
        print('epoch',mode,seed,epoch+1,trace['updates'],round(cpu()-start,3),
              resource.getrusage(0).ru_maxrss,flush=True)
        save()
    check(trace['examined']==a.epochs*n and trace['updates']==total,'training coverage')
    files={initial.name:sha(initial.read_bytes())}
    reports={}
    for net,f,format in ((model,'net.safetensors','fp32'),
                          (bytes_model(model),'net.int8.safetensors','int8')):
        files[f]=export(path/f,net,{**meta,'epoch':a.epochs,'format':format})
        reloaded,header=restore(path/f)
        reports[format]=diagnostics(reloaded,group,a.batch,mode,shuffle)
    atomic(path/'training.json',dict(tag=tag,config=h,trace=trace,fit=reports,files=files))
    print('trained',mode,seed,files['net.int8.safetensors'],reports['int8']['root'],
          round(cpu()-start,4),round(time.monotonic()-wall,4),resource.getrusage(0).ru_maxrss,flush=True)
    return True


def fit(a):
    freeze()
    torch.set_num_interop_threads(1)
    group,digest,header,keys=load_data(a.data)
    source=header['source']
    check((a.smoke or header['size']>=128) and len(keys)==header['size'] and
          set(a.modes)<=set(TREATMENTS) and len(set(a.modes))==len(a.modes) and
          0<=a.pause and 1<=a.epochs<=120 and 1<=a.batch<=256 and 0<a.lr<=.03,'domain')
    print('archive',digest,len(keys),source['fold'],source['questions'],flush=True)
    for seed in a.seeds:
        for mode in a.modes:
            if not train(a,group,digest,header,mode,seed):return


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('data','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--modes',nargs='+',default=list(TREATMENTS))
    ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS))
    ap.add_argument('--smoke',action='store_true')
    for k,v in dict(width=48,layers=2,batch=96,epochs=12,lr=.002,pause=0).items():
        ap.add_argument('--'+k,type=type(v),default=v)
    fit(ap.parse_args())

