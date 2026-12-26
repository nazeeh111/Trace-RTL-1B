"""Compose word and gate programs under a single external proof contract.

Run each request in a dedicated main-thread process. The original input
is written to result.v before any model is loaded. Use a fresh destination.
"""
from circuit_bus import (HERE,Path,sys,visible,tournament,rtl,patch,json,bounded,
                         check,cpu,PROPOSAL_CPU,threading,digest,CONTRACT,ATTEMPTS,
                         replay,Runner as Parent)
import argparse
import mix
from contextlib import contextmanager


@contextmanager
def private_modules():
    # Separate the identically named engine and steering modules during
    # import. Do not reload Torch or unload any other active modules.
    key='quotient'
    prior=sys.modules.pop(key,None)
    sys.path.insert(0,str(HERE.parent/'expert'))
    try:yield
    finally:
        sys.path.remove(str(HERE.parent/'expert'))
        if prior is not None:sys.modules[key]=prior
        else:sys.modules.pop(key,None)


with private_modules():
    from networks import Generator,code as network_code,MODES
    import fast_policy

raw_programs=mix.variants
ROOT=HERE/'results'
EXPERT=HERE.parent/'expert'/'results'
DEFAULT=EXPERT/'sparse2'


def code():
    return digest(Path(__file__).read_bytes()+(network_code()+fast_policy.code()+visible.revision()+
                  tournament.revision()).encode())


def gate(name,weight=DEFAULT):
    suffix='@'+str(weight/'base.safetensors')+'@'+str(weight/'policy.safetensors')
    if name in ('conditional','permuted','disabled','quantized'):return name+suffix
    if name=='conditioned':return name+'@'+str(weight/'base.safetensors')
    if name in ('contract','switch','ordered','support'):return name
    compact=EXPERT/'retention'/'targetcost26b'
    if name in ('joint','gate'):return name+'@'+str(compact/'best.safetensors')
    if name in ('blended','blendcontrol'):
        return gate('conditional' if name=='blended' else 'disabled',weight)+'+'+gate('joint')+'+0.5'
    raise ValueError('unknown gate model')


def schedule(mode,policy,root=ROOT):
    check(mode in (*MODES,'none'),'unregistered hypothesis')
    return 'compose:'+mode+':'+str(root)+':'+policy


class Runner(Parent):
    def __init__(self,policy):
        self.compose=policy.startswith('compose:')
        if not self.compose:
            super().__init__(policy)
            return
        _,mode,path,prior=policy.split(':',3)
        with patch.object(rtl,'build',fast_policy.build):
            super().__init__(prior)
        self.writer=None if mode=='none' else Generator(mode,Path(path))
        self.assets=dict(code=code(),gate=self.assets,
                         generator=self.writer.info if self.writer else None)
        self.meta['frontier']=self.assets
        self.words=None
        self.saved=None

    def prepare(self,cfg):
        if self.compose:check(self.assets['code']==code(),'constructor changed')
        return super().prepare(cfg)

    def variants(self,*args,**kwargs):
        parent=None
        for label,g in raw_programs(*args,**kwargs):
            if label=='compiler':parent=g
            yield label,g
        check(parent is not None,'missing structural graph')
        key=digest(parent.binary())
        if self.saved is None:
            words,record=self.writer.generate(parent)
            self.saved=(key,words,record)
            self.words=dict(record,reused=False)
        else:
            check(self.saved[0]==key,'compiler changed during trial')
            words=self.saved[1]
            self.words=dict(self.saved[2],reused=True)
        # The merge arena independently proves compatible functions. Do
        # not throw away a larger whole word before local equivalence tests.
        for label,g in words:yield label,g

    def propose(self,cfg,module,top,history):
        parent=Parent.propose.__wrapped__
        if not self.compose or self.writer is None:return parent(self,cfg,module,top,history)
        if not history:
            self.saved=None
            self.words=None
        with patch.object(mix,'variants',self.variants):
            data,trace=parent(self,cfg,module,top,history)
        check(self.words is not None,'word stage bypassed')
        trace.update(word_generation=self.words)
        return data,trace


Runner.propose=bounded.guard(Runner.propose,cpu,PROPOSAL_CPU)


def optimize(source,top,directory,*,contract=None,benchmark=False,platform=None,
             mode='trained',model='quantized',weights=DEFAULT,root=ROOT,attempts=ATTEMPTS,
             sites=32,beam=3,limit=7,host='analytic'):
    check(threading.current_thread()==threading.main_thread(),'main thread required')
    with patch.object(rtl,'Runner',Runner):
        return rtl.optimize(source,top,directory,policy=schedule(mode,gate(model,weights),root),
           contract=contract,benchmark=benchmark,platform=platform,attempts=attempts,sites=sites,
           beam=beam,limit=limit,host=host,best_of_eight=True)


def compare(args):
    with patch.object(tournament,'Runner',Runner):
        return tournament.run(args)


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('top')
    p.add_argument('directory',type=Path)
    p.add_argument('--nangate45-2ns',action='store_true')
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--route',type=Path)
    p.add_argument('--replay',type=Path)
    p.add_argument('--mode',choices=(*MODES,'none'),default='trained')
    p.add_argument('--model',choices=['conditional','permuted','disabled','quantized','conditioned',
        'contract','switch','ordered','support','joint','gate','blended','blendcontrol'],default='quantized')
    p.add_argument('--host',choices=['analytic','learned'],default='analytic')
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--weights',type=Path,default=DEFAULT)
    for k,v in dict(sites=32,beam=3,limit=7,attempts=ATTEMPTS).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    src=a.source.read_bytes()
    kw=dict(contract=CONTRACT if a.nangate45_2ns else None,benchmark=a.benchmark,platform=a.route)
    if a.replay:
        result,info=replay(src,a.top,a.replay,a.directory,**kw)
    else:
        result,info=optimize(src,a.top,a.directory,mode=a.mode,model=a.model,root=a.root,weights=a.weights,
                       attempts=a.attempts,sites=a.sites,beam=a.beam,limit=a.limit,host=a.host,**kw)
    print(json.dumps(dict(accepted=info['accepted'],reason=info['reason'],result=digest(result))))


if __name__=='__main__':run()
