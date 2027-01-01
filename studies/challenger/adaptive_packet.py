"""Normalized processor packet adapter and offline weight release.

Input is a normalized top/module packet from the existing processor front
end, a pinned model directory and its manifest digest, plus this method's
own preceding reports. The module is data. The implementation flow and
the independent acceptance decision stay outside this constructor.
"""
from pathlib import Path
from contextlib import redirect_stdout
import io
import argparse,base64,json,resource
import torch
from adaptive_policy import (Controller,MODES,CAUGHT,FACTOR_KEYS,supported,code as policy,
    sha,raw,cpu,require)
from adaptive_network import load as read_model
from adaptive_factor import load as read_factor
from adaptive_joint import Site
from adapt_word import discover
from joint_flags import recover


FORMAT='adaptive-alu.1'


def code():return sha(Path(__file__).read_bytes()+policy().encode())


def needed(mode):
    cfg=MODES[mode]
    keys=[]
    if cfg.generator in FACTOR_KEYS:keys.append(cfg.generator)
    if cfg.generator in ('writer','initial','shuffle'):
        keys.append('shuffle-writer' if cfg.shuffled or cfg.generator=='shuffle' else
                    'writer-initial' if cfg.generator=='initial' else 'writer')
    if cfg.ranking not in ('analytic','size','direct'):
        keys.append('shuffle-value' if cfg.shuffled else cfg.ranking)
    if cfg.emitted:keys.append('adjust')
    return keys


def release(out,trained,shuffled=(),seed=1373,*,factors=(),shuffle_factors=(),
            global_factors=(),independent_factors=()):
    """Copy only named safetensors. No examples, ledgers or processor data."""
    require(trained and 0<=seed<2**30,'release inputs')
    plan={}
    identities=set()
    for is_shifted,dirs in ((False,trained),(True,shuffled)):
        for k,folder in enumerate(dirs):
            names=('writer','value') if is_shifted else ('writer','writer-initial','value','px','slim','full')
            if not is_shifted and (folder/'adjust.safetensors').is_file():names+=('adjust',)
            for name in names:
                if k and name in ('px','slim','full'):continue
                path=folder/(name+'.safetensors')
                model,header=read_model(path)
                info=header['metadata']
                spec=info['recipe'] if isinstance(info['recipe'],dict) else info
                require(spec['shuffle']==is_shifted,'wrong ablation weights')
                identities.add((spec['fit'],spec['development']))
                key='shuffle-'+name if is_shifted else name
                file=key+'-'+str(k)+'.safetensors'
                data=path.read_bytes()
                plan.setdefault(key,[]).append((file,data,header['params']))
    sets=(('factor',factors),('shuffle-factor',shuffle_factors),('global-factor',global_factors),
          ('isolated-factor',independent_factors))
    for label,dirs in sets:
        for k,folder in enumerate(dirs):
            for suffix in (('','-initial') if label=='factor' else ('',)):
                path=folder/('factor'+suffix+'.safetensors')
                model,header=read_factor(path)
                spec=header['metadata']['recipe']
                require(bool(spec['shuffle'])==(label=='shuffle-factor') and
                    bool(model.cfg['identity'])==(label=='global-factor') and
                    bool(model.cfg['independent'])==(label=='isolated-factor'),'factor control mismatch')
                require((header['metadata']['epoch']==0)==bool(suffix),'initialization mismatch')
                identities.add((spec['fit'],spec['development']))
                key=label+suffix
                file=key+'-'+str(k)+'.safetensors'
                plan.setdefault(key,[]).append((file,path.read_bytes(),header['params']))
    require(len(identities)==1,'training or tuning data changed')
    inventory={key:[dict(file=file,sha=sha(data),params=params) for file,data,params in records]
               for key,records in plan.items()}
    modes=[k for k in MODES if set(needed(k))<=set(plan)]
    manifest=raw(dict(format=FORMAT,code=code(),seed=seed,models=inventory,modes=modes,
               split=list(identities)[0],budget=dict(programs=60,reports=3,period_ns=2.)))+b'\n'
    out.mkdir(exist_ok=True)
    if (out/'manifest.json').exists():
        require((out/'manifest.json').read_bytes()==manifest,'refuse changed release')
    for records in plan.values():
        for file,data,_ in records:
            loc=out/file
            if loc.exists():require(loc.read_bytes()==data,'changed model file')
            else:loc.write_bytes(data)
    (out/'manifest.json').write_bytes(manifest)
    return sha(manifest)


def open_controller(folder,weights,mode):
    raw_manifest=(folder/'manifest.json').read_bytes()
    require(sha(raw_manifest)==weights,'manifest digest')
    info=json.loads(raw_manifest)
    require(info['format']==FORMAT and info['code']==code() and mode in info['modes'],'wrong software')
    models={}
    for name in needed(mode):
        pack=[]
        for k,row in enumerate(info['models'][name]):
            require(row['file']==name+'-'+str(k)+'.safetensors','unexpected checkpoint')
            path=folder/row['file']
            require(sha(path.read_bytes())==row['sha'],'weight fingerprint')
            loader=read_factor if name in FACTOR_KEYS else read_model
            model,header=loader(path)
            require(header['params']==row['params'],'weight shape')
            pack.append(model)
        require(pack,'empty model')
        models[name]=pack
    return Controller(models,mode,seed=info['seed'],identity=weights)


def resolve(top,module):
    # Some legacy recovery diagnostics write to standard output. Keep the
    # packet stream unambiguous and exclude input details from receipts.
    with redirect_stdout(io.StringIO()):
        rec,proof=next(discover(top,module))
        taps=None
        try:rec,taps=recover(rec)
        except (ValueError,ArithmeticError):pass
    return Site.recovered(rec,taps),proof.get('rewrites',0)


def package(text,trace):
    return dict(trace=trace,rtl=base64.b64encode(text).decode('ascii') if text else None)


def uncovered(mode,reason,slot):
    return [package(None,dict(engine=code(),program=sha(raw([mode,reason,slot])),
        error=reason,choices=dict(policy=mode,slot=slot),stats=dict(queries=0,coverage='abstain')))]


def propose(data,mode='repair'):
    """Return one next active offer or up to three precommitted static offers.

    Expected keys: top, module, store, weights, history. Each history item
    contains the previous program digest and optionally both area and slack.
    Only the external verifier is authorized to return a changed design.
    """
    start=cpu()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    history=data.get('history',[])
    controller=open_controller(Path(data['store']),data['weights'],mode)
    require((not history or controller.active) and len(history)<3,'history not applicable')
    slot=len(history)+1
    try:site,normal=resolve(data['top'],data['module'])
    except CAUGHT+(StopIteration,):
        return uncovered(mode,'no complete word',slot)
    reason=supported(site)
    if reason:return uncovered(mode,reason,slot)
    # Replayed requests are charged at most 52 CPU s each, allowing all
    # three active invocations to stay below 180 s on normalized input.
    limit=(52. if controller.active else 156.)-(cpu()-start)
    try:
        batch=controller.submit(site,normalizations=normal,history=history,
            next_only=controller.active,limit_cpu=limit)
    except TimeoutError:return uncovered(mode,'construction CPU cap',slot)
    for text,trace in batch:
        trace['stats']['packet_cpu']=cpu()-start
    return [package(text,trace) for text,trace in batch]


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out',type=Path)
    ap.add_argument('--trained',type=Path,nargs='+',required=True)
    ap.add_argument('--shuffled',type=Path,nargs='*',default=())
    ap.add_argument('--seed',type=int,default=1373)
    for key in ('factors','shuffle-factors','global-factors','independent-factors'):
        ap.add_argument('--'+key,type=Path,nargs='+',default=())
    a=ap.parse_args()
    print(release(a.out,a.trained,a.shuffled,a.seed,factors=a.factors,shuffle_factors=a.shuffle_factors,
        global_factors=a.global_factors,independent_factors=a.independent_factors))

