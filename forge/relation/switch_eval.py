"""Replay a conditional model with unchanged, relabelled and small controls."""
from pathlib import Path
from collections import Counter,defaultdict
import torch,numpy as np,resource,time,argparse,json,hashlib,math
from switch_router import StreamManifest,Tree,moments,stream
from switch_model import Policy,sha,read
from trial import select,check

def save(path,record):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(record,sort_keys=True,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def profile(policy):
    seen=sum(policy.visits.values())
    return dict(unique=len(policy.visits),requests=seen,
                effective=math.exp(-sum((k/seen)*math.log(k/seen) for k in policy.visits.values())) if seen else 0.)

def model(path,base,mode,keep):
    if mode not in ('on','off','shuffle','half','int8'):raise ValueError('mode')
    return Policy(path,base,int8=mode=='int8',capacity=keep,
                  ablation=mode if mode in ('off','shuffle') else '',scale=.5 if mode=='half' else 1.)

@torch.inference_mode()
def evaluate(source,fold,policy):
    """Collect matching arities together to minimize page faults.
    The production and training interpreters must agree on each state.
    Grouping preserves all examples. Dynamic activation quantization
    depends on the batch and its accuracy here is only diagnostic.
    """
    begin=time.monotonic();tic=time.process_time()
    tree=Tree(policy.tree_data,policy.tree.k)
    groups=defaultdict(list)
    manifest=StreamManifest()
    totals=Counter()
    for idx,n,tag,x,y in stream(source,fold):
        manifest.add(idx,n,tag,len(x))
        route=tree(moments(x))
        if policy.mode=='off':route.fill(0)
        for k in np.unique(route):
            ids=torch.from_numpy(np.flatnonzero(route==k))
            groups[int(k),n].append((x[ids],y[ids]))
    for (k,n),blocks in sorted(groups.items()):
        x,y=[torch.cat(b) for b in zip(*blocks)]
        for a,b in zip(x.split(96),y.split(96),strict=True):
            before=policy.visits.copy()
            scores=policy.logits(a,n)
            if policy.mode!='off':
                target=(k+max(1,tree.k//3))%tree.k if policy.mode=='shuffle' else k
                if policy.visits-before!=Counter({target:len(a)}):raise ArithmeticError('routing disagreement')
            if not b.any(1).all():raise ArithmeticError('no label')
            lp=scores.log_softmax(1)
            hit=b.gather(1,lp.argmax(1,keepdim=True)).squeeze(1)
            top=b.gather(1,lp.topk(min(5,b.shape[1]),1).indices).any(1)
            nll=-lp.masked_fill(~b,-torch.inf).logsumexp(1)
            totals.update(rows=len(a),hit=hit.sum().item(),top=top.sum().item(),nll=nll.double().sum().item(),
                          actions=b.numel(),tokens=len(a)*2*n)
    m=totals['rows']
    return dict(totals,accuracy=totals['hit']/m,top5=totals['top']/m,mean_loss=totals['nll']/m,
                manifest=manifest.key(),cpu=time.process_time()-tic,wall=time.monotonic()-begin,**profile(policy))

def run(args):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/'report.json'
    start=time.monotonic();tic=time.process_time()
    names=set()
    if args.test=='program':
        data=select(args.source,args.start,args.stop,'mixed',args.count)
        manifest=hashlib.sha256(''.join(r[0] for r in data).encode()).hexdigest()
        config=dict(count=args.count,manifest=manifest,start=args.start,stop=args.stop,split='mixed',
                    sources=dict(Counter(r[2] for r in data)),beam=args.beam,extra=args.extra,limit=args.limit)
    else:config=dict(split=args.test)
    config.update(base=sha(args.base),test=args.test,code=sha(Path(__file__)))
    report=json.loads(path.read_text()) if path.exists() else dict(config,arms={})
    if any(report[k]!=v for k,v in config.items()):raise ValueError('stale benchmark')
    print('inputs',config,flush=True)
    for label,loc,mode in args.arm:
        if label in names or not label.replace('-','').isalnum():raise ValueError('arm')
        names.add(label)
        before=time.process_time()
        policy=model(loc,args.base,mode,args.keep)
        meta,tensors=read(loc)
        policy.tree_data=tensors['routing']
        identifier=sha(loc)
        load=time.process_time()-before
        if label in report['arms']:
            row=report['arms'][label]
            if row['model']!=identifier or row['mode']!=mode:raise ValueError('arm changed')
            if args.test=='program' and sha(args.out/(label+'.json'))!=row['digest']:raise ValueError('rows changed')
            continue
        if args.test=='program':
            row,raw=check(data,'c1+'+loc,label,args.beam,'joint',args.extra,args.limit,('contract',1,policy))
            if row['model']!=identifier:raise ArithmeticError('model identity')
            row.update(profile(policy))
            file=args.out/(label+'.json')
            file.write_text(json.dumps(raw,separators=(',',':'))+'\n')
            row.update(digest=sha(file))
        else:
            row=evaluate(args.source,args.test,policy)
            row.update(model=identifier)
            if report.get('manifest',row['manifest'])!=row['manifest']:raise ArithmeticError('split mismatch')
            report['manifest']=row['manifest']
        row.update(prepare_cpu=load,mode=mode,experts=meta['parameters']['experts'],
                   rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print(label,row,flush=True)
        report['arms'][label]=row
        report.update(current=[time.process_time()-tic,time.monotonic()-start])
        save(path,report)
        del policy

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('test',choices=['dev','mixed','program'])
    for k in ('source','base','out'):p.add_argument(k,type=Path)
    p.add_argument('--arm',nargs=3,action='append',required=True)
    for k,v in dict(start=600,stop=1190,count=1536,beam=4,extra=0,limit=7,keep=64).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
