"""Graph-conditioned and unconditional programs on the same held-out requests."""
from pathlib import Path
from collections import Counter,defaultdict
import time,resource,sqlite3,json,hashlib,argparse
import numpy as np
import torch
from prior import address,profile,encode
from deep import Policy,Backbone,REV
from trial import select,check
from search import configure
from corpus import read

class Grouped:
    """Keep workloads batched without mixing the contexts of different graphs."""
    @torch.inference_mode()
    def __init__(self,policy,context,index,mode,group=16):
        self.policy=policy
        self.index=index
        x=torch.from_numpy(context)
        if mode=='shuffle':x=x.roll(1,dims=0)
        self.context=None
        self.prior=mode=='prior'
        if not self.prior and mode!='off' and policy.net.mode!='off':
            self.context=torch.cat([
                policy.net.condition(x[i:i+group],policy.backbone,remove=mode=='remove')
                for i in range(0,len(x),group)
            ])

    @torch.inference_mode()
    def predict(self,batch):
        a=encode(batch,self.policy.decoder)
        b,m,h=a.shape
        f=torch.from_numpy(a.reshape(-1,h))
        owners=torch.tensor([self.index[p] for x,p in batch]).repeat_interleave(m)
        z=f[:,0] if self.prior else self.policy.net.score(f,owners,self.context)
        n=len(batch[0][0])
        out=torch.full((b,5*n*n),-1.e4)
        out[:,address(n)]=z.reshape(b,m)
        return out.log_softmax(1).numpy()

def profiles(path,data):
    todo={key:p for key,seed,kind,p,a in data}
    by_graph=defaultdict(list)
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        roots={db.execute('select source from examples where id=?',(key,)).fetchone()[0] for key in todo}
        for source,key,body in db.execute("select source,id,body from examples where fold='mixed' order by source,id"):
            if source in roots:
                by_graph[source].append((key,body))
    members={}
    parts=[]
    for idx,(source,rows) in enumerate(sorted(by_graph.items())):
        for key,_ in rows:
            if key in todo:members[todo[key]]=idx
        parts.append(profile([read(body)[0] for key,body in rows[:72]]))
    if len(members)!=len(todo):raise ValueError('inconsistent membership')
    return np.stack(parts),members

def main(args):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    t=time.process_time();w=time.monotonic()
    data=select(args.source,args.start,args.stop,'mixed',args.count)
    ctx,member=profiles(args.source,data)
    manifest=hashlib.sha256(''.join(r[0] for r in data).encode()).hexdigest()
    report=dict(count=args.count,manifest=manifest,start=args.start,stop=args.stop,split='mixed',
                contexts=len(ctx),profile=hashlib.sha256(ctx.tobytes()).hexdigest(),
                decoder=hashlib.sha256(args.decoder.read_bytes()).hexdigest(),quantized=args.int8,
                sources=dict(Counter(r[2] for r in data)),arms={})
    print('inputs',report,flush=True)
    base=None
    if args.base:
        a=time.process_time()
        base=Backbone(args.base,args.int8)
        report['load_cpu']=round(time.process_time()-a,4)
        report['backbone']=REV
    for name,path,mode in args.arm:
        if name in report['arms'] or not name.replace('-','').isalnum():raise ValueError('label')
        t0=time.process_time()
        if mode=='ordinary':
            net=configure(path)
        elif mode in ('operand','operand-disabled','operand-int8'):
            from operand import Policy as OperandPolicy
            decoder=OperandPolicy(path,args.decoder,q8=args.int8 or mode=='operand-int8',
                                  ablate=mode=='operand-disabled')
            net=('contract',1,decoder)
            path='c1+'+path
        else:
            if mode not in ('normal','off','remove','shuffle','prior'):raise ValueError('comparison')
            model=Policy(path,args.decoder,base,quantized=args.int8,off=mode in ('off','prior'))
            ranked=Grouped(model,ctx,member,mode)
            net=('contract',1,ranked)
            path='c1+'+path
        prep=round(time.process_time()-t0,4)
        row,full=check(data,path,name,args.beam,'joint',args.extra,args.limit,net)
        row.update(mode=mode,prepare_cpu=prep)
        print(name,row,flush=True)
        report['arms'][name]=row
        report.update(cpu=round(time.process_time()-t,4),wall=round(time.monotonic()-w,4),
                      rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (args.out/(name+'.json')).write_text(json.dumps(full,separators=(',',':'))+'\n')
        tmp=args.out/'report.tmp'
        tmp.write_text(json.dumps(report,indent=2)+'\n')
        tmp.replace(args.out/'report.json')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','decoder','out'):p.add_argument(k,type=Path)
    p.add_argument('--base',type=Path)
    p.add_argument('--int8',action='store_true')
    p.add_argument('--arm',nargs=3,action='append',required=True)
    for k,v in dict(start=60,stop=240,count=1024,beam=4,extra=0,limit=7).items():p.add_argument('--'+k,type=int,default=v)
    main(p.parse_args())
