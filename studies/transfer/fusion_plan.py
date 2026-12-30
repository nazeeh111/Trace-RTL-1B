"""Options and checkpoint commitments shared by author and parent."""
from dataclasses import asdict,dataclass


def require(test,reason):
    if not test:raise ValueError(reason)


@dataclass(frozen=True)
class Options:
    rewrite:str='full'
    source:str='write'
    compare:str='timing'
    movement:str='carry'
    width:int=64
    limit:int=4
    budget:int=24

    def validate(self):
        require(self.rewrite in ('full','graph','independent','cut','unchanged','teacher',
                'implementation','counter','shuffle','off') and self.source in ('library','write') and
                self.compare in ('timing','symbolic','size','short') and
                self.movement in ('carry','pass','separate','inject','reverse') and
                0<=self.budget<=48 and 1<=self.limit<=12 and 1<=self.width<=128,
                'unregistered constructor setting')


def assumptions(root,opts,settings,identity,study,sha):
    opts.validate()
    files={'weights':root/('relational/rel89dcheck.json.gz' if opts.source=='library'
                       else 'foundry/fit91A/final.int8.safetensors')}
    if opts.compare=='timing':files['price']=study/'whole/results/weights/timing.safetensors'
    reconstruction={}
    state=None
    if opts.rewrite!='off':
        state=settings(root,opts.rewrite)
        reconstruction['id']=identity(state[1])
    info=dict(rewrite=reconstruction,options=asdict(opts),
            hashes={name:sha(f.read_bytes()) for name,f in files.items()})
    return info,files,state
