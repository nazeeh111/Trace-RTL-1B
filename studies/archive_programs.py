"""Check all released arithmetic and switch policy exports against their logs.

Use --from-run only to audit and install the named outputs from a freshly
reproduced experiment directory. Loading each family in its own interpreter
avoids collisions between the verifier and independent research modules.
No optimizer state, executable pickle or processor source is loaded here.
"""
from pathlib import Path
import argparse,hashlib,importlib,json,subprocess,sys,shutil

ROOT=Path(__file__).resolve().parent
NAMES={
    'invent':('first47constant first47full first47scalar first47shuffled gauge46early gauge46mid gross46 inter46a inter46b inter46mid learn47test operator481877full operator481877scalar operator481877shuffled operator48839constant operator48839full operator48839marginal operator48839proxy operator48839scalar operator48839shuffled operator48881full operator48881scalar operator48881shuffled phase47coarse phase47imitate phase47shuffled phase47value stage481289 stage481591 stage48887').split(),
    'tiles':('exact48cost exact48diversity exact48imitate learn48first risk48v1 risk48v2').split(),
    'rails':('learn49 learn49blind learn49fixed learn49joint learn49no-interaction learn49proxy learn49shuffled learn49topology learn52base react52').split(),
    'weave':('actor50fixed actor50immediate actor50marginals actor50shuffled demo50 pilot50 val50dense val50immediate val50joint val50local val50no-feedback val50selfimmediate val50selfjoint val50selfno-feedback val50shuffled val50template val50unpriced val50wide').split(),
    'rotation':('divider51future divider51immediate relief51full relief51joint relief51limited relief51local relief51nophase relief51prior relief51shuffle').split(),
}
MODELS={
    'gauge-and-operands':'gauge.restore','arrival':'arrival.read_policy',
    'interaction':'interaction.restore','mode-factor':'field.read_model',
    'paired-expenditure':'charges.restore','interval-tensor':'potentials.restore',
    'partial-gate-value':'outlook.recover','joint-preimage-actor':'author.recover',
    'shift-allocator':'divider.restore','switch-relief':'opportunity.restore',
}


def require(x,msg):
    if not x:raise ValueError(msg)


def check(folder):
    logs=list(folder.glob('*.json'))
    require(len(logs)==1,'missing or ambiguous log '+folder.name)
    stats=json.loads(logs[0].read_bytes())
    entries=next(stats[k] for k in ('checks','check','performance','artifacts','validation') if k in stats)
    keep=[logs[0]]
    checks=[]
    for step in ('initial','last','int8'):
        f=folder/(step+'.safetensors')
        b=f.read_bytes()
        meta=json.loads(json.loads(b[8:8+int.from_bytes(b[:8],'little')])['__metadata__']['trace'])
        mark=hashlib.sha256(b).hexdigest()
        require(mark==next(entries[step][k] for k in ('sha','checksum','hash') if k in entries[step]),
                'checkpoint hash '+str(f))
        kind=meta.get('kind',meta.get('model'))
        pkg,method=MODELS[kind].split('.')
        network,record=getattr(importlib.import_module(pkg),method)(f)
        require(meta==record and not network.training,'wrong export')
        require(meta['precision']==('int8' if step=='int8' else 'float32'),'wrong precision')
        plan=dict(meta['meta'])
        if kind=='gauge-and-operands':
            epoch=plan.pop('epoch')
            require(epoch==(-1 if step=='initial' else len(stats['log'])-1),'training progress')
        checks.append((kind,plan,meta['config']))
        keep.append(f)
    require(checks[0]==checks[1]==checks[2],'mixed training runs')
    return keep,stats['cpu']


def process(family,src,compare=False):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(ROOT/family))
    # Each main module sets up the corresponding native dependencies.
    importlib.import_module(dict(invent='gauge',tiles='basis',rails='potentials',
                                  weave='program',rotation='circuit')[family])
    base=ROOT/family/'results'
    billed=0.
    count=0
    for name in NAMES[family]:
        folder=src/family/name if src else base/name
        try:keep,seconds=check(folder)
        except Exception as e:raise ValueError(name) from e
        if compare:
            # Timing, allocator peaks and optimizer states may differ.
            # Both run logs are independently bound to their exports.
            released,_=check(base/name)
            for x,y in zip(keep[:3],released[:3]):
                require(x.read_bytes()==y.read_bytes(),'different checkpoint '+str(x))
        elif src:
            dst=base/name
            dst.mkdir(parents=True,exist_ok=True)
            for f in keep:
                require(not f.is_symlink(),'symlink')
                out=dst/f.name
                if out.exists():require(f.read_bytes()==out.read_bytes(),'immutable run '+name)
                else:shutil.copyfile(f,out)
        billed+=seconds
        count+=1
    print(family,count,'runs',3*count,'exports',round(billed,3),'recorded CPU seconds',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sel=p.add_mutually_exclusive_group()
    sel.add_argument('--from-run',type=Path)
    sel.add_argument('--verify-run',type=Path)
    p.add_argument('--family',choices=NAMES)
    a=p.parse_args()
    if a.family:process(a.family,a.verify_run or a.from_run,a.verify_run is not None)
    else:
        for name in NAMES:
            cmd=[sys.executable,__file__,'--family',name]
            if a.from_run:cmd.extend(['--from-run',str(a.from_run)])
            if a.verify_run:cmd.extend(['--verify-run',str(a.verify_run)])
            subprocess.run(cmd,check=True)
