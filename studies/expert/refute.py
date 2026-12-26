"""Match imitation, verified substitutions, counterexample pressure and
optimal first actions on the same live relations. Train from scratch.

A failing substitution refutes one continuation, never the instruction
itself. The priced auxiliary arms exclude globally shortest actions from
the negative pairs. The policy has no access to the source at inference.
"""
import colearn as fit
from colearn import check,Counter,defaultdict,hashlib,np,torch,F,Path,sha
from trails import code as trace_version,stream
from corpus import identity
from unittest.mock import patch
import argparse


REFERENCE=fit.dataset
VERSION=fit.code
TASKS=('witness','splice','errors','permuted','cells','cells-errors','cells-permuted')


def code():
    return sha(Path(__file__).read_bytes()+(VERSION()+trace_version()).encode())


def dataset(path,contexts,recipe,source,roots,fold,length,priced):
    if fold!='fit':return REFERENCE(source,roots,fold,length,priced)
    groups=defaultdict(list)
    counts=Counter()
    parents=set()
    manifest=hashlib.sha256()
    actual=hashlib.sha256()
    ids=set()
    paired=recipe.endswith(('errors','permuted'))
    exact=recipe.startswith('cells')
    for tag,seed,p,y,d,w,e in stream(path,length,contexts):
        k=identity(p)
        check(k not in ids and 1<=w<=7,'duplicate or invalid length')
        ids.add(k)
        parents.add(seed)
        counts['states']+=1
        counts['d%d'%d]+=1
        counts['moves']+=len(y)
        counts['original']+=int((y&1).sum())
        counts['valid']+=int((e==0).sum())
        counts['unseen']+=int(((e==0)&((y&1)==0)).sum())
        counts['exact_conflict']+=int(d>0 and not ((e==0)&((y&4)>0)).any())
        manifest.update(repr((tag,seed,k,d,w)).encode()+y.tobytes()+e.tobytes())
        denial=e.astype(np.int32)
        # Protect every known shortest move in priced experiments,
        # including moves requiring a completely different continuation.
        if exact:denial[(y&2)>0]=0
        bad=denial>0
        if recipe.endswith('permuted'):
            rng=np.random.default_rng(int(sha(('shuffle-v1/'+k).encode())[:16],16))
            denial[bad]=rng.permutation(denial[bad])
        if paired:
            counts['negatives']+=int(bad.sum())
            counts['single']+=int((denial==1).sum())
        label=y.astype(np.int32)+(denial<<8)
        actual.update(label.astype('<i4').tobytes())
        groups[len(p.inputs)].append((p,label,d,w))
    check(len(ids)>0,'empty training')
    meta=dict(sha=manifest.hexdigest(),targets=actual.hexdigest(),counts=dict(counts),
              parents=len(parents),priced=exact)
    return groups,meta,parents,ids


def loss(net,x,y,d,w,a):
    z,length=net(x)
    logp=z.log_softmax(1)
    original=(y&1)>0
    count=y>>8
    if a.label.startswith('cells'):
        target=torch.where((d>0)[:,None],(y&4)>0,original)
        short=torch.where((d>0)[:,None],(y&2)>0,original)
        duration=torch.where(d>=0,d,w)
    else:
        target=original if a.label=='witness' else count==0
        duration=w
        short=None
    move=fit.objective(logp,target,a.spread)
    if short is not None:
        move=(1-a.soft)*move+a.soft*fit.objective(logp,short,a.spread)
    penalty=torch.zeros_like(move)
    if a.label.endswith(('errors','permuted')):
        check(not (target&(count>0)).any(),'paired against positive')
        # A violation on one row gets highest weight. Weight normalization
        # preserves the amount of supervision under permutation.
        wt=(count>0).float()/count.clamp_min(1).float()
        anchor=(z*target).sum(1)/target.sum(1)
        penalty=(F.softplus(z-anchor[:,None]+1)*wt).sum(1)/wt.sum(1).clamp_min(1.e-6)
    l=F.cross_entropy(length,duration,reduction='none')
    return (move+a.length*l+a.contrast*penalty).mean(),dict(
        rows=len(x),policy=float(move.detach().sum()),contrast=float(penalty.detach().sum()),
        duration=float(l.detach().sum()),actions=y.numel())


def main(a):
    db=a.trails
    del a.trails
    check(a.limit>0 and 0<=a.contrast<=2,'recipe')
    def rows(*args):return dataset(db,a.contexts,a.label,*args)
    with patch.multiple(fit,dataset=rows,code=code,loss=loss):
        fit.main(a)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('source','roots','trails','out'):p.add_argument(field,type=Path)
    p.add_argument('--label',choices=TASKS,required=True)
    p.add_argument('--contexts',choices=['root','source','both'],default='source')
    p.add_argument('--mode',choices=['all','local','point','joint','marginal'],default='all')
    for key,v in dict(seed=663,epochs=8,width=32,batch=96,limit=11520,until=0,
                      lr=.003,spread=.22,soft=.12,length=.15,contrast=.35).items():
        p.add_argument('--'+key,type=type(v),default=v)
    main(p.parse_args())
