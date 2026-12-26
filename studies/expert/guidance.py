"""Compare the original and continued Transformer at every decision."""
from policybeam import (code as decoder,torch,np,Path,Counter,Advisor,load,check,sha,
                        file_sha,Analytic)
import importlib.util


def conditioning():
    # The reference compiler has an unrelated module with the same
    # filename. Do not change global import paths while it is active.
    key='support_conditioned_transformer'
    spec=importlib.util.spec_from_file_location(key,Path(__file__).with_name('fusion.py'))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


C=conditioning()


def code():
    return sha(Path(__file__).read_bytes()+(C.signature()+decoder()).encode())


def individual(value):
    items=value.split('@')
    kind=items[0]
    paths=[Path(t) for t in items[1:]]
    if kind in ('conditioned','conditional','disabled','permuted','quantized'):
        check(len(paths)==(1 if kind=='conditioned' else 2),'expected base and optional index')
        ablation={'disabled':'off','permuted':'shuffle'}.get(kind,'')
        net=C.Policy(*paths,ablation=ablation,int8=kind=='quantized',
                     fallback=Analytic(),capacity=16)
        assets=dict(policy=kind,base=file_sha(paths[0]))
        if len(paths)>1:assets['index']=file_sha(paths[1])
        return Advisor(kind,net),assets
    check(len(paths)<=1,'single model expected')
    policy,meta=load(kind,*paths)
    return policy,dict(policy=kind,assets=meta)


def probabilities(x):
    return torch.from_numpy(x.astype(np.float32,copy=False)).log_softmax(1).numpy()


class Blend:
    """Use a shared learned retirement head with interchangeable gate priors."""
    def __init__(self,gate,keep,alpha):
        check(keep.name=='joint' and 0<=alpha<=1,'expected joint policy')
        self.gate,self.keep,self.alpha=gate,keep,alpha
        self.model=gate.model
        self.stats=Counter()

    def score(self,batch):
        z,_,m=self.gate.score(batch)
        x,k,legal=self.keep.score(batch)
        check(np.array_equal(m,legal),'inconsistent feasibility')
        self.stats.update(frontiers=len(batch),batches=1)
        combined=self.alpha*probabilities(z)+(1-self.alpha)*probabilities(x)
        return combined,k,legal


def build(expr):
    args=expr.split('+')
    if len(args)==1:return individual(expr)
    check(len(args)==3,'blend expects a prior, a joint model and a mixing coefficient')
    first,info=individual(args[0])
    keep,other=individual(args[1])
    strength=float(args[2])
    return Blend(first,keep,strength),dict(policy='blend',gate=info,keep=other,alpha=strength)


def visits(model):
    return getattr(model.model,'visits',Counter()).copy()

