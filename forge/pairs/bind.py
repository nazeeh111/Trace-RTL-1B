"""Materialize a five-action decoder for one circuit, from portable weights.

The context path uses no area or timing labels. It sees only a pre-ABC
network. The base TinyLlama is a separate, revision-pinned dependency.
"""
from pathlib import Path
import argparse, copy, tempfile
from policy import Adapter, Builder, torch
from cache import Backbone, REV, SHA, describe, contexts, encode, unpack
from package import store, read, sha, quantize_model
from collect import slim, run

def export(decoder,update,dest):
    init=torch.load(decoder,weights_only=True,map_location='cpu')
    raw=torch.load(update,weights_only=True,map_location='cpu')
    ctl=raw['control']
    if ctl['initial']!=sha(decoder):raise ValueError('different base policy')
    info=dict(kind='conditional-v1',decoder=init['config'],adapter=ctl,epoch=raw['epoch'],backbone=REV,sha=SHA)
    weights={'builder.'+k:v for k,v in init['weights'].items()}
    weights.update({'adapter.'+k:v for k,v in raw['state'].items()})
    return store(dest,weights,info)

def normalize(src,top):
    from audit import validate, unrestricted
    validate(top)
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)
        (d/'source.v').write_bytes(unrestricted(src))
        rename=f'rename {top} top\n' if top!='top' else ''
        log=run(d,['yosys','-p',f'''read_verilog -noautowire source.v
synth -top {top} -noabc
check -assert
{rename}write_json pre.json'''])
        if 'Warning:' in log:raise ValueError('pre-ABC synthesis warning')
        return slim(d/'pre.json')

class Conditional:
    def __init__(self,path):
        meta,weights=read(Path(path))
        if meta['kind']!='conditional-v1' or meta['backbone']!=REV or meta['sha']!=SHA:
            raise ValueError('unrecognized adapter')
        self.meta=meta
        cfg=meta['adapter']['config']
        self.mode=cfg['mode']
        if self.mode not in ['source','target','pair','graph','source_lora','fixed','lora','neutral']:
            raise ValueError('adapter mode')
        self.context=self.mode in ['source_lora','fixed','lora','neutral']
        if not (1<=cfg['width']<=256 and 1<=cfg['rank']<=256):raise ValueError('adapter width')
        spec=meta['decoder']
        if not (4<=spec['h']<=512 and 0<=spec['depth']<=12 and spec['features'] in (8,16,40)):
            raise ValueError('decoder specification')
        self.net=Builder(**spec)
        self.net.load_state_dict({k[8:]:v for k,v in weights.items() if k.startswith('builder.')})
        self.net.eval()
        state={k[8:]:v for k,v in weights.items() if k.startswith('adapter.')}
        self.adapter=Adapter(head=self.net.out[-1],mean=state['mean'],sd=state['sd'],end=state['end'],**cfg)
        self.adapter.load_state_dict(state)
        self.adapter.eval()
        if not (torch.equal(self.net.out[-1].weight,state['base_w']) and
                torch.equal(self.net.out[-1].bias,state['base_b'])):
            raise ValueError('readout mismatch')

    @torch.no_grad()
    def bind(self,context,*,remove=False,disable=False,q8=False):
        """Condition on one cached circuit. remove ablates LoRA, disable all circuit input."""
        x,z,u=context
        w,b=self.adapter.condition(x,z,u,remove,disable)
        if not (len(w)==1 and torch.isfinite(w).all() and torch.isfinite(b).all()):
            raise ValueError('nonfinite or non-singleton context')
        net=copy.deepcopy(self.net)
        net.out[-1].weight.copy_(w[0])
        net.out[-1].bias.copy_(b[0])
        return quantize_model(net) if q8 else net.eval()

    def instantiate(self,source,top,backbone=None,*,q8=False,remove=False,disable=False):
        if self.context and backbone is None and not disable:
            raise ValueError('missing pretrained backbone')
        if self.context and not disable and not torch.equal(self.adapter.end,backbone.end):
            raise ValueError('backbone norm mismatch')
        if not disable and (self.context or self.mode=='graph'):
            ctx=condition_data(normalize(source,top),backbone if self.context else None)
        else:ctx=(torch.zeros(1,1),None,None)
        return self.bind(ctx,remove=remove,disable=disable,q8=q8)

@torch.no_grad()
def condition_data(pre,model):
    sig,vec,_=describe(pre)
    vec=torch.from_numpy(vec)[None,:]
    if model is None:return (vec,None,None)
    z,u=contexts(model,torch.from_numpy(sig)[None,:,:])
    z,u=unpack(encode(z[0],u[0]))
    return vec,torch.from_numpy(z)[None,:,:],torch.from_numpy(u)[None,:,:]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['decoder','update','dest']:p.add_argument(k,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    print(export(a.decoder,a.update,a.dest))
    print(Conditional(a.dest).meta)
