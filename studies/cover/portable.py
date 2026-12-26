"""CPU, per-output-channel signed int8 exports of the cover policy."""
from pins import read as read_model, Pins
from fit import torch, json, Policy, Path, check, digest
from actions import FORGE, sys
sys.path.append(str(FORGE/'recover'))
from package import quantized,dynamic,replace,store,read
from safetensors import safe_open


def compress(src,dest):
    net=read_model(src)
    with safe_open(str(src),framework='pt') as f:
        cfg=json.loads(f.metadata()['config'])
    data=net.state_dict()
    for name,layer in net.named_modules():
        if isinstance(layer,torch.nn.Linear):
            q,scale=quantized(data.pop(name+'.weight'))
            data[name+'.int8']=q
            data[name+'.scale']=scale
    header=dict(kind='signed-cover-v1',precision='int8',origin=digest(src),config=cfg,
                parameters=sum(x.numel() for x in net.parameters()))
    store(dest,data,header)
    _,precision=load(dest)
    check(precision=='int8','bad export')
    return digest(dest)


def load(path):
    with safe_open(str(path),framework='pt') as f:
        fields=f.metadata() or {}
    if set(fields)=={'config'}:return read_model(path),'float32'
    head,weights=read(path)
    check(head['kind']=='signed-cover-v1' and head['precision']=='int8','wrong model')
    arch=head['config']['arch']
    make=Pins if arch['model'] in ('roles','flat','unpriced') else Policy
    net=make(**arch)
    check(sum(x.numel() for x in net.parameters())==head['parameters'],'parameter mismatch')
    linear=[]
    for name,layer in net.named_modules():
        if not isinstance(layer,torch.nn.Linear):continue
        q,scale=weights.pop(name+'.int8'),weights.pop(name+'.scale')
        check(q.shape==layer.weight.shape and scale.shape==(layer.out_features,),'int8 dimensions')
        weights[name+'.weight']=q.float()*scale[:,None]
        linear.append((name,q,scale))
    net.load_state_dict(weights,strict=True)
    for name,q,scale in linear:
        layer=net.get_submodule(name)
        replace(net,name,dynamic(q,scale,layer.bias.detach() if layer.bias is not None else None))
    return net.eval(),'int8'


if __name__=='__main__':
    source=Path(sys.argv[1])
    target=Path(sys.argv[2])
    torch.set_num_threads(1)
    print(compress(source,target))
