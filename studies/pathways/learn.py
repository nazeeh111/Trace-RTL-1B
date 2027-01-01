"""Train the hidden-wire predictor against registered teacher treatments.

All learned heads start from identical random values within each seed.
Each training pass sees each eligible state once, with the same minibatch
order. Candidate and area labels are never model inputs. Measure every
head on the same low-area witnesses, including a separate root-only line.
These are diagnostic targets, not the test for mapped or routed area.
"""
from material import (Path,sha,raw,check,np,cpu,resource,Counter,freeze,argparse,json,
                      torch,Dataset,design,K)
import material
from design import Blueprint,objective
from policy import bytes_model
from proposals import accelerated
from safetensors.torch import save_file,load_file
from safetensors import safe_open
import math,time,contextlib,os


MODES={
    'full':(0,True,'full'),
    'behavior':(1,False,'full'),
    'area':(0,False,'full'),
    'formal':(1,True,'full'),
    'shuffle':(2,True,'full'),
    'scratch':(0,True,'none'),
    'scores':(0,True,'scores'),
    'context':(0,True,'context'),
}
SEEDS=(5741,13967,46093)
KIND='hidden-signals-set-1'


def code():
    return sha(Path(__file__).read_bytes()+material.code().encode()+
               Path(design.__file__).read_bytes()+(design.HERE/'assignment.cpp').read_bytes())


def atomic(path,body):
    tmp=path.with_suffix('.pending')
    tmp.write_bytes(body)
    tmp.replace(path)


def export(path,net,header):
    state={k:v.detach().contiguous() for k,v in sorted(net.state_dict().items())}
    tmp=path.with_suffix('.next')
    save_file(state,str(tmp),metadata={'description':raw(header).decode()})
    tmp.replace(path)
    return sha(path.read_bytes())


def restore(path):
    with safe_open(path,framework='pt') as f:
        h=json.loads(f.metadata()['description'])
    check(h['kind']==KIND and h['config']['engine']==code() and
          h['format'] in ('fp32','int8') and h['spec']['trunk']==MODES[h['config']['mode']][2],
          'unrecognized wire model')
    net=Blueprint(**h['spec'])
    if h['format']=='int8':net=bytes_model(net)
    p=load_file(str(path))
    check(all(torch.isfinite(v).all() for v in p.values()) and
          all((v>0).all() for k,v in p.items() if k.endswith('.s')),'invalid weights')
    expected=net.state_dict()
    check(set(p)==set(expected) and
          all(v.dtype==expected[k].dtype and v.shape==expected[k].shape for k,v in p.items()),'tensor metadata')
    net.load_state_dict(p,strict=True)
    return net.eval(),h


def report(total,n):
    wires,hit,bad,bits,pred,false,perfect,omitted,loss=total.tolist()
    return dict(n=n,loss=loss/max(1,n),wires=int(wires),hit=int(hit),pred=int(pred),false=int(false),
                exact=int(perfect),missed_slots=int(omitted),bits=int(bits),bit_errors=int(bad),
                recall=hit/max(1,wires),precision=(pred-false)/max(1,pred),error=bad/max(1,bits))


@torch.inference_mode()
def evaluate(net,data,batch,root=False):
    net.eval()
    results=torch.zeros(9,dtype=torch.float64)
    n=0
    for (key,ix) in data.schedule(batch,0,dev=True,root=root):
        x,t,_=data.batch(key,ix,0)
        o=net(*x)
        loss,stats=objective(o,*t,True)
        results+=stats
        n+=len(ix)
    check(n>0 and torch.isfinite(results).all(),'no valid evaluation')
    return report(results,n)


def progress(run):
    return [round(run[k],5) for k in ('loss','recall','precision','error')]+[run['exact']]


def iteration(net,data,opt,spec,epoch,trace,checkpoint,pause):
    seed=spec['seed']
    seq=data.schedule(spec['batch'],seed+2917*epoch)
    label,formal,_=MODES[spec['mode']]
    t=cpu()
    net.train()
    for j,(key,ix) in enumerate(seq):
        if j<trace['batch']:continue
        x,targets,flags=data.batch(key,ix,label)
        opt.zero_grad(set_to_none=True)
        o=net(*x)
        loss,stats=objective(o,*targets,feedback=formal)
        step=epoch+j/len(seq)
        lr=spec['lr']*(.12+.88*(1+math.cos(math.pi*step/spec['epochs']))*.5)
        for group in opt.param_groups:group['lr']=lr
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        trace['current']+=stats
        trace['batch']=j+1
        trace['updates']+=1
        trace['examples']+=len(ix)
        trace['rows']+=len(ix)*x[0].size(1)
        if trace['updates']%200==0 or trace['updates']==pause:
            print('step',spec['mode'],seed,trace['updates'],round(float(loss.detach()),5),
                  round(float(norm),4),trace['examples'],float(round(cpu()-t,4)),
                  resource.getrusage(0).ru_maxrss,flush=True)
            trace['cpu']+=cpu()-t
            checkpoint()
            if pause==trace['updates']:return False
            t=cpu()
    trace['cpu']+=cpu()-t
    return True


def plan(a,mode,seed,data):
    return dict(kind=KIND,engine=code(),input=data.key,mode=mode,seed=seed,width=a.width,
                layers=a.layers,epochs=a.epochs,batch=a.batch,lr=a.lr,torch=str(torch.__version__),
                endpoints=['best area wire recall','best area set','best area root recall'])


def fit(a,mode,seed,data):
    start=cpu()
    wall=time.monotonic()
    cfg=plan(a,mode,seed,data)
    folder=a.out/(mode+'-'+str(seed))
    folder.mkdir(parents=True,exist_ok=True)
    info=folder/'training.json'
    if info.exists():
        summary=json.loads(info.read_bytes())
        check(summary['config']==cfg and all(sha((folder/k).read_bytes())==h for k,h in summary['files'].items()),
              'finished model mismatch')
        print('cached',folder.name,summary['files']['net.int8.safetensors'],flush=True)
        return True
    torch.manual_seed(seed)
    net=Blueprint(width=cfg['width'],layers=cfg['layers'],trunk=MODES[mode][2])
    parameters=sum(v.numel() for v in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.003)
    header=dict(kind=KIND,spec=net.spec,format='fp32',config=cfg)
    path=folder/'last.pt'
    beginning=folder/'initial.safetensors'
    trace=dict(epoch=0,batch=0,updates=0,examples=0,rows=0,cpu=0.,history=[],
               current=torch.zeros(9,dtype=torch.float64))
    if path.exists():
        saved=torch.load(path,map_location='cpu',weights_only=True)
        check(saved['config']==cfg and saved['initial']==sha(beginning.read_bytes()),'changed checkpoint')
        net.load_state_dict(saved['model'],strict=True)
        opt.load_state_dict(saved['opt'])
        trace=saved['trace']
        initial=saved['initial']
        torch.set_rng_state(saved['rng'])
        del saved
    else:
        initial=export(beginning,net,{**header,'epoch':0})
    def checkpoint():
        tmp=folder/'last.partial'
        torch.save(dict(config=cfg,initial=initial,model=net.state_dict(),opt=opt.state_dict(),
                        trace=trace,rng=torch.get_rng_state()),tmp)
        tmp.replace(path)
    print('plan',mode,seed,sha(raw(cfg)),parameters,trace['epoch'],trace['updates'],flush=True)
    while trace['epoch']<cfg['epochs']:
        if not iteration(net,data,opt,cfg,trace['epoch'],trace,checkpoint,a.pause):return False
        train=report(trace['current'],data.summary['fit'])
        dev=evaluate(net,data,a.batch)
        root=evaluate(net,data,a.batch,True)
        trace['epoch']+=1
        trace['batch']=0
        trace['current'].zero_()
        trace['history'].append(dict(train=train,dev=dev,root=root,updates=trace['updates']))
        check(trace['examples']==data.summary['fit']*trace['epoch'],'coverage')
        checkpoint()
        print('epoch',mode,seed,trace['epoch'],progress(train),progress(dev),progress(root),
              round(trace['cpu'],4),resource.getrusage(0).ru_maxrss,flush=True)
    header['epoch']=trace['epoch']
    files={beginning.name:initial}
    files['net.safetensors']=export(folder/'net.safetensors',net,header)
    q=bytes_model(net)
    files['net.int8.safetensors']=export(folder/'net.int8.safetensors',q,{**header,'format':'int8'})
    q2,_=restore(folder/'net.int8.safetensors')
    with accelerated():
        quant=dict(dev=evaluate(q2,data,a.batch),root=evaluate(q2,data,a.batch,True))
        check(quant['root']==evaluate(q,data,a.batch,True),'invalid int8 replay')
    model,_=restore(folder/'net.safetensors')
    check(trace['history'][-1]['root']==evaluate(model,data,a.batch,True),'invalid fp32 replay')
    report_data=dict(config=cfg,files=files,parameters=parameters,quant=quant,split=data.summary,
                     trajectory={k:v for k,v in trace.items() if k not in ('current','cpu')})
    atomic(info,raw(report_data)+b'\n')
    times=dict(train_cpu=trace['cpu'],last_session_cpu=cpu()-start,last_wall=time.monotonic()-wall,
               peak_kib=resource.getrusage(0).ru_maxrss,examples_s=trace['examples']/trace['cpu'],
               rows_s=trace['rows']/trace['cpu'])
    atomic(folder/'resources.json',raw(times)+b'\n')
    print('trained',mode,seed,files['net.int8.safetensors'],progress(quant['dev']),
          progress(quant['root']),times,flush=True)
    return True

def run(a):
    freeze()
    torch.set_num_interop_threads(1)
    t=cpu()
    corpus=Dataset(a.data)
    check(corpus.meta['model'] is not None or set(a.modes)=={'scratch'},'missing V4 features')
    print('archive',corpus.key,corpus.summary,cpu()-t,resource.getrusage(0).ru_maxrss,flush=True)
    for seed in a.seeds:
        for mode in a.modes:
            if not fit(a,mode,seed,corpus):break


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    p.add_argument('--modes',nargs='+',choices=MODES,default=['full'])
    for k,v in dict(width=48,layers=2,epochs=8,batch=144,lr=.003,pause=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    a=p.parse_args()
    check(1<=a.epochs<=80 and 1<=a.batch<=1024 and 0<a.lr<=.1 and a.pause>=0,'training settings')
    run(a)
