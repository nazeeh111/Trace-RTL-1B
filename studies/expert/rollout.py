"""Measure held-out local substitutions with a fixed symbolic decoder.

Only the bounded training corpus's development partition is read here.
Root labels are used after inference for diagnostics. No dictionary,
ground truth distance, witness or price table is passed to any policy.
"""
from root_data import stream,code as roots_code
from spectrum import (Policy as Signed,code as spectrum_code,direct,torch,np,Path,check,sha)
from phase import map_all,replay,code as phase_code
from operand import Policy as Compact,address
from switch_model import Policy as Sparse,signature
from shrink import solve,oracle
from cell_labels import FORGE
from package import sha as file_sha
from collections import Counter,defaultdict
import argparse
import json
import time
import resource

WEIGHTS=FORGE/'weights'
SCRATCH=WEIGHTS/'wide-scratch-327.safetensors'
INDEX=WEIGHTS/'switch-1b.safetensors'


def code():
    files=['shrink.py','search.py','terminal.cpp','contract.cpp','specification.py']
    return sha(b''.join((FORGE/'relation'/k).read_bytes() for k in files)+Path(__file__).read_bytes()
           +(roots_code()+signature()+spectrum_code()+phase_code()).encode())


class Analytic:
    """Contraction and support-based comparisons with no training."""
    def __init__(self,mode='contract'):
        self.mode=mode
        self.fallbacks=0

    def predict(self,batch):
        n=len(batch[0][0])
        scores,_=oracle(batch,'contract',np.random.default_rng(822),0)
        if self.mode=='contract':return scores
        if n>12 or any(p.mask.bit_length()>256 for x,p in batch):
            self.fallbacks+=len(batch)
            return scores
        # Count how much one action can shrink each exact minimum
        # support. Weight the joint intersection most, parity least.
        v=direct(batch).astype(np.float32)
        def rank(i):
            return v[:,:,i+1]+2*v[:,:,i+2]+.5*v[:,:,i+4]+.125*v[:,:,i+3]
        change=2*rank(0)+rank(8)+.3*rank(24)
        scores[:,address(n)]+=change*3
        return torch.from_numpy(scores).log_softmax(1).numpy()


def load(key,weight=None,index=INDEX,parts=None,alpha=1.):
    metadata={}
    def register(k,path):
        metadata[k]=file_sha(path)
        return path
    def sparse(mode=''):
        return Sparse(register('index',index),register('base',SCRATCH),parts=parts,ablation=mode,capacity=16)
    def compact(name):
        path=register(name,WEIGHTS/(name+'.safetensors'))
        base=register('single',WEIGHTS/'paired-f17.safetensors') if name=='operand-prior-327' else None
        return Compact(path,decoder=base)
    if key=='contract':model='contract'
    elif key=='support':model=Analytic('support')
    elif key=='wide':model=compact('wide-scratch-327')
    elif key=='early':model=compact('operand-early')
    elif key=='coverage':model=compact('c-coverage-222')
    elif key=='prior':model=compact('operand-prior-327')
    elif key in ('entropy','fold'):model=key
    elif key in ('switch','shuffle','off'):
        model=sparse('' if key=='switch' else key)
    elif key in ('signed','switchmix','compactmix','widemix','handmix'):
        check(weight is not None,'specify signed weights')
        companion={'switchmix':sparse,'compactmix':lambda:compact('c-coverage-222'),
                   'widemix':lambda:compact('wide-scratch-327'),'handmix':lambda:Analytic('support'),
                   'signed':Analytic}[key]()
        check((key=='signed' and alpha==1) or (key!='signed' and 0<alpha<1),'interpolation')
        model=Signed(register('signed',weight),companion,alpha)
    else:raise ValueError('unknown model '+key)
    return model,metadata


def write(path,data):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n')
    tmp.replace(path)


def prices(batch):
    options=[(len(p.inputs),a) for p,solutions in batch for a in solutions]
    if not options:return [[] for p,c in batch]
    rows=iter(map_all(options))
    return [[replay(p,a,next(rows)) for a in seq] for p,seq in batch]


@torch.inference_mode()
def roots(group,model):
    grouped=defaultdict(list)
    for tag,p,*_ in group:grouped[len(p.inputs)].append((tag,p))
    result={}
    for n,rows in grouped.items():
        batch=[(p.inputs,p) for tag,p in rows]
        y,_=oracle(batch,model,np.random.default_rng(829),.55)
        z=y[:,address(n)]
        check(np.isfinite(z).all(),'root policy')
        for (tag,p),row in zip(rows,z,strict=True):result[tag]=np.argsort(-row,kind='stable')[:4].tolist()
    return result


def measure(group,model,a):
    t=time.process_time()
    w=time.monotonic()
    ranks=roots(group,model)
    root_cpu=time.process_time()-t
    inputs=[(p,[inc]) for tag,p,inc,*_ in group]
    baseline=prices(inputs)
    rows=[]
    for (tag,p,inc,d,x,c,b),base in zip(group,baseline,strict=True):
        row=dict(tag=tag,base=base[0],length=len(inc.gates),distance=d,joint=not p.cartesian(),
                 choices=ranks[tag],n=len(p.inputs),rollouts={})
        if d>0:
            top=np.array(ranks[tag])
            row.update(best=int(c.min()),first_cost=int(c[top[0]]),four_cost=int(c[top].min()),
                       first_xor=int(x[top[0]]),fewest=int(x.min()))
            check(replay(p,b,map_all([(len(p.inputs),b)])[0])==row['best'],'teacher price')
        rows.append(row)
    requests=[(p,min(a.limit,len(inc.gates))) for _,p,inc,*_ in group]
    metrics={}
    for beam in a.beams:
        start=time.process_time()
        programs,visits=solve(requests,model,beam=beam,limit=a.limit,batch=a.batch,policy=a.contract)
        middle=time.process_time()
        cost=prices([(p,ans) for (p,limit),ans in zip(requests,programs,strict=True)])
        for i,(items,charges) in enumerate(zip(programs,cost,strict=True)):
            row=rows[i]
            z=dict(expanded=visits[i],solutions=len(items),retained=row['base'],first=None,cheapest=None,
                   shortest=None,optimum=False)
            if items:
                choice=min(range(len(items)),key=lambda j:(charges[j],len(items[j].gates),j))
                q=items[choice]
                z.update(first=charges[0],cheapest=charges[choice],shortest=min(len(v.gates) for v in items),
                         retained=min(row['base'],charges[choice]),gates=q.gates,roots=q.roots)
                if row['distance']>0:
                    check(z['shortest']>=row['distance'],'missed shorter candidate')
                    for price,v in zip(charges,items,strict=True):
                        if len(v.gates)==row['distance']:
                            check(price>=row['best'],'missed cheaper candidate')
                            z['optimum']|=price==row['best']
                if row['distance']==-1:check(z['shortest']>4,'spurious lower bound')
            row['rollouts'][str(beam)]=z
        metrics[str(beam)]=dict(search=middle-start,price=time.process_time()-middle)
    return dict(records=rows,root_cpu=root_cpu,cost=metrics,cpu=time.process_time()-t,wall=time.monotonic()-w)


def summarize(chunks,beams):
    summary=Counter()
    result={str(b):Counter() for b in beams}
    for chunk in chunks:
        summary.update(cpu=chunk['cpu'],wall=chunk['wall'],root_cpu=chunk['root_cpu'])
        for beam,c in chunk['cost'].items():result[beam].update(c)
        for row in chunk['records']:
            d=row['distance']
            base=row['base']
            summary.update(total=1,baseline=base,joint=int(row['joint']))
            if d>0:
                summary.update(exact=1,feasible=int(row['first_cost']!=255),
                    price_hits=int(row['first_cost']==row['best']),top_four=int(row['four_cost']==row['best']),
                    xor_hits=int(row['first_xor']==row['fewest']))
                summary['depth%d'%d]+=1
                summary['hit%d'%d]+=int(row['first_cost']==row['best'])
            for beam,item in row['rollouts'].items():
                solved=bool(item['solutions'])
                gain=base-item['retained']
                result[beam].update(solved=int(solved),expanded=item['expanded'],
                   joint_solved=int(solved and row['joint']),improved=int(gain>0),retained=item['retained'],
                   saved=gain,shortest=int(d>0 and item['shortest']==d),optimal=int(item['optimum']),
                   first_improves=int(solved and item['first']<base),
                   first_saved=0 if not solved else max(0,base-item['first']))
    return dict(roots=dict(summary),search={k:dict(v) for k,v in result.items()})


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check(0<=a.count<=3072 and 1<=a.batch<=192 and 2<=a.limit<=8 and
          all(1<=v<=32 for v in a.beams) and len(a.beams)==len(set(a.beams)),'bound')
    t=time.process_time()
    w=time.monotonic()
    data=list(stream(a.roots,a.source,'dev'))
    check(len(data)==3072,'unexpected dev size')
    if a.count:data=data[:a.count]
    model,assets=load(a.policy,a.weight,a.index,a.parts,a.alpha)
    digest=sha(repr(data).encode())
    cfg={k:getattr(a,k) for k in ('policy','alpha','limit','batch','beams','contract','count')}
    cfg.update(code=code(),corpus=digest,assets=assets)
    identifier=sha(json.dumps(cfg,sort_keys=True).encode())
    a.out.mkdir(parents=True,exist_ok=True)
    config=a.out/'config.json'
    if config.exists():check(json.loads(config.read_text())==cfg,'changed configuration')
    else:write(config,cfg)
    costs=dict(setup_cpu=time.process_time()-t,setup_wall=time.monotonic()-w)
    chunks=[]
    for i in range(0,len(data),a.batch):
        tasks=data[i:i+a.batch]
        path=a.out/('%05d.json'%i)
        if not path.exists():
            chunk=measure(tasks,model,a)
            write(path,dict(id=identifier,**chunk))
        item=json.loads(path.read_text())
        check(item['id']==identifier and [j['tag'] for j in item['records']]==[q[0] for q in tasks],
              'mismatched block')
        chunks.append(item)
        if len(chunks)%4==1:print(i,len(tasks),round(item['cpu'],3),round(item['wall'],3))
        if a.until and len(chunks)>=a.until:return
    metrics=summarize(chunks,a.beams)
    report=dict(config=cfg,metrics=metrics,**costs,rss_kib=resource.getrusage(0).ru_maxrss,gpu_seconds=0)
    write(a.out/'report.json',report)
    print(metrics)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('source','roots','out'):p.add_argument(field,type=Path)
    p.add_argument('--policy',required=True)
    p.add_argument('--index',type=Path,default=INDEX)
    p.add_argument('--parts',type=Path)
    p.add_argument('--weight',type=Path)
    p.add_argument('--alpha',type=float,default=1.)
    p.add_argument('--beams',type=int,nargs='+',default=[1,4])
    p.add_argument('--contract',type=int,choices=(0,1,2,3),default=1)
    for name,val in dict(batch=64,limit=6,count=0,until=0).items():p.add_argument('--'+name,type=int,default=val)
    run(p.parse_args())
