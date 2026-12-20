"""Interleave reference and cached cold/warm decisions on identical data."""
from cached_switch import Reference,Policy,torch
from switch_data import stream
from package import sha
from collections import Counter
from pathlib import Path
import argparse,resource,time,json,hashlib

def workload(source,limit):
    result=[]
    for i,n,tag,x,y in stream(source,'dev'):
        for a in x.split(8):
            if len(a)>0:
                result.append((a,n))
                if sum(len(v) for v,_ in result)>=limit:return result
    raise ValueError('insufficient material')
def check(index,base,blocks,dynamic,reps,capacity):
    args=dict(int8=dynamic,capacity=capacity)
    start=time.process_time()
    a=Reference(index,base,**args)
    b=Policy(index,base,**args)
    setup=time.process_time()-start
    elapsed={'reference':[],'cached':[]}
    wall={key:[] for key in elapsed}
    counters=[]
    for j in range(reps):
        pair=[('reference',a),('cached',b)]
        if j%2:pair.reverse()
        outputs=[]
        for name,net in pair:
            now=time.monotonic();cpu=time.process_time()
            outputs.append([net.logits(x,n) for x,n in blocks])
            elapsed[name].append(time.process_time()-cpu)
            wall[name].append(time.monotonic()-now)
        digest=hashlib.sha256()
        for x,y in zip(*outputs,strict=True):
            torch.testing.assert_close(x,y,atol=0,rtol=0)
            digest.update(x.numpy().tobytes())
        if a.visits!=b.visits:raise AssertionError('router disagreement')
        counters.append(dict(routes=len(b.visits),loads=b.loads,digest=digest.hexdigest()))
    if len(set(r['digest'] for r in counters))!=1:raise ValueError('nonstationary runtime')
    return dict(cpu=elapsed,wall=wall,replay=counters,setup_cpu=setup,
        speedup=sum(elapsed['reference'])/sum(elapsed['cached']))
def run(args):
    torch.set_num_threads(1)
    if args.source:
        rows=workload(args.source,args.count)
    else:
        torch.manual_seed(37)
        rows=[(torch.randn(3,n*(n-1)*5//2,53),n) for n in [4,6,3,4]]
    report=dict(model=sha(args.index),base=sha(args.base),states=sum(len(a) for a,n in rows),
        actions=sum(len(a)*a.size(1) for a,n in rows),cpu_threads=1,gpu_seconds=0,capacity=args.capacity,
        source='dev' if args.source else 'synthetic values',code=sha(Path(__file__).with_name('cached_switch.py')))
    print('states',report['states'],flush=True)
    for key,mode in [('fp32',False),('int8',True)]:
        item=check(args.index,args.base,rows,mode,args.repeats,args.capacity)
        report[key]=item
        print(key,item['speedup'],item['cpu'],item['replay'][0],flush=True)
    report['peak_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if args.out:args.out.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'weights'
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path)
    p.add_argument('--index',type=Path,default=root/'switch-smoke16.safetensors')
    p.add_argument('--base',type=Path,default=root/'wide-scratch-327.safetensors')
    p.add_argument('--out',type=Path)
    p.add_argument('--capacity',type=int,default=12)
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--count',type=int,default=128)
    run(p.parse_args())
