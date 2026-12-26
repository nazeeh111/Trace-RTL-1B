"""Exploratory reruns on compiler graphs, never a proof of RTL delivery."""
from word_program import generate,load,version,choose,check,sha,Path
from alternatives import summary
from diagnose import equivalence,measured,cpu,stamp
from tablegen import read,write,raw
import subprocess
import argparse


def policy(encoding,scheduler):
    if encoding.endswith('.safetensors'):
        from assembler import restore,torch
        torch.set_num_threads(1)
        enc,meta=restore(Path(encoding))
        e=sha(Path(encoding).read_bytes())
    else:enc=e=encoding
    if scheduler.endswith('.safetensors'):
        from chooser import restore,torch
        torch.set_num_threads(1)
        control,info=restore(Path(scheduler))
        s=sha(Path(scheduler).read_bytes())
    else:control=s=scheduler
    return enc,control,[e,s]


def verify_map(src,g):
    r={}
    t=cpu()
    try:
        r.update(cec=equivalence(src,g),proof_cpu=cpu()-t)
        area,slack,key=measured([g])[0]
        r.update(area=area,slack=slack,mapped=key)
    except (KeyError,ArithmeticError,ValueError,subprocess.TimeoutExpired) as exc:
        r.update(error=type(exc).__name__,diagnostic=sha(str(exc).encode()))
    return dict(r,implementation=cpu()-t)


def run(a):
    methods={}
    for spec in a.plan:
        tag,split,encoding,scheduler=spec.split('=',3)
        check(tag.isalnum() and tag not in methods,'method label')
        methods[tag]=(split,*policy(encoding,scheduler))
    common=dict(code=sha(Path(__file__).read_bytes()+version().encode()),tools=stamp())
    for name in a.only:
        target=a.out/name
        target.mkdir(exist_ok=True,parents=True)
        g=load(a.input/(name+'.aig'))
        table={}
        start=cpu()
        regions,n=choose(g)
        preparation=cpu()-start
        for key,(split,encoder,controller,model) in methods.items():
            began=cpu()
            q,history=generate(g,regions,split,encoder,controller)
            duration=cpu()-began
            digest=sha(q.binary())
            req=dict(input=sha(g.binary()),name=name,policy=model,partition=split,
                     schedule=sha(raw(history)),graph=digest,**common)
            dst=target/(key+'.json')
            if dst.is_file():
                row=read(dst)
                check(row['request']==req,'changed method')
            else:
                if digest in table:effect=dict(table[digest],implementation=0.,memo=True)
                else:effect=verify_map(g,q)
                row=dict(request=req,implementation=effect,profile=summary(q),compile=duration,
                         prepare=preparation,regions=len(regions),tries=n)
                write(dst,row)
            effect=table[digest]=row['implementation']
            print(name,key,q.score(),effect.get('area'),effect.get('slack'),effect.get('error'),
                  round(cpu()-began,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--plan',nargs='+',required=True)
    p.add_argument('--only',nargs='+',required=True)
    run(p.parse_args())
