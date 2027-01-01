"""Precompute disjoint stripes of a live, sequential expert continuation.

Only the primary process may finish and publish the model. Helpers have
their own progress directory. A complete stripe can be attached while a
lower-numbered stripe is pending. Completed work is never overwritten.
Every stochastic minibatch uses a seed local to a particular expert.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json,os,sys,subprocess,time,resource

def require(p,s):
    if not p:raise ValueError(s)


def digest(p):return sha256(p.read_bytes()).hexdigest()


def install(work,target,part):
    # Never race the sequential worker. Pending lower partitions are
    # reserved for that worker. The helper's range is contiguous.
    receipt=f'stripe{part:02}.json'
    data=f'experts-{part:04}.safetensors'
    require((work/'job.json').read_bytes()==(target/'job.json').read_bytes(),'configuration mismatch')
    old=target/receipt
    info=json.loads((work/receipt).read_bytes())
    require(info['part']==part and info['job']==sha256((work/'job.json').read_bytes().rstrip(b'\n')).hexdigest()
           and info['sha']==digest(work/data),'checkpoint identity')
    if old.is_file():
        require(digest(target/data)==info['sha'] and json.loads(old.read_bytes())['sha']==info['sha'],
                'independent training disagreement')
        return 'independent-match'
    # The base process executes all missing partitions in increasing order.
    # Decline a transfer if it is close to this partition.
    if part<3 or not any(not (target/f'stripe{i:02}.json').exists() for i in range(part-2)):
        return 'primary-near'
    if (target/f'stripe{part:02}.progress').exists():return 'in-progress'
    if (target/data).exists():require(digest(target/data)==info['sha'],'existing checkpoint')
    else:os.link(work/data,target/data)
    os.link(work/receipt,target/receipt)
    require(digest(target/data)==info['sha'],'transfer mismatch')
    return 'attached'


def run(a):
    require(3<=a.first<a.end<=38 and a.private.resolve()!=a.target.resolve(),'range')
    command=[sys.executable,'-u',str(Path(__file__).with_name('contrast.py')),
            *map(str,(a.lessons,a.original,a.parts,a.v4,a.private)),'--arm',a.arm,
            '--seed',str(a.seed),'--stripes',*map(str,range(a.first,a.end))]
    with subprocess.Popen(command) as child:
        try:
            for part in range(a.first,a.end):
                file=a.private/f'stripe{part:02}.json'
                while not file.is_file():
                    try:rc=child.wait(timeout=15)
                    except subprocess.TimeoutExpired:continue
                    require(rc==0 and file.is_file(),'helper stopped')
                print('stripe handoff',part,install(a.private,a.target,part),flush=True)
            require(child.wait()==0,'helper failure')
        except BaseException:
            if child.poll() is None:child.terminate()
            raise
    print('helper cost',sum(resource.getrusage(-1)[:2]),resource.getrusage(-1).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('lessons','original','parts','v4','target','private'):p.add_argument(key,type=Path)
    p.add_argument('--arm',required=True)
    for key in ('seed','first','end'):p.add_argument('--'+key,type=int,required=True)
    run(p.parse_args())

