"""Fixed writer architectures, feedback channels and decoding budgets."""
from dataclasses import dataclass,replace


@dataclass(frozen=True)
class Writer:
    model:str
    profile:str='flat'
    source:str='write'
    decision:str='scale'
    estimate:str=''
    width:int=64
    limit:int=12


def catalogue():
    setup='duplex/fork74A/selected.int8.safetensors'
    primary=Writer('foundry/fit91A/final.int8.safetensors')
    price='foundry/ref94/contrast-6511/'
    def priced(base,mode):
        if mode in ('timing','first','size','scale'):return replace(base,decision=mode)
        return replace(base,decision='transfer',estimate=price+mode+'.safetensors')
    modes=('routed','mapped','shuffle','absolute','remap','timing','scale','first','size')
    table={}
    sources={'posterior':primary,'imitation':replace(primary,model='foundry/fit91B/final.int8.safetensors'),
          'predecessor':Writer(setup,'cost'),
          'classical':Writer('relational/rel89dcheck.json.gz',source='library'),
          'flip':replace(primary,source='flip'),'blind':replace(primary,source='blind'),
          'uniform':replace(primary,source='uniform')}
    for key in ('88A','88B','88C','88D','88E','88F'):
        sources['train'+key]=Writer(f'foundry/fit{key}/final.int8.safetensors')
    for name in ('direct','best','delta','raw','prices_only','no_evidence','shuffled','symbolic'):
        sources[name]=Writer(f'foundry/learn92/{name}-3209/final.int8.safetensors','physical')
    for tag,base in sources.items():
        for mode in modes:table[tag+'_'+mode]=priced(base,mode)
    return table
