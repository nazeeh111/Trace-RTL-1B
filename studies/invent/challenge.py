"""Repeat unconstrained-input source proofs and matched native OpenROAD layouts.

The optional external candidate is supplied by digest, never by the DUT.
No public receipt contains source Verilog from a processor.
"""
from compose import (sha,raw,Path,require,Task,Word,install,default,library,groups,sources,
                      module,Compiler,cpu,code as synthesis)
from native import measure,argparse,MAPS,code as gate
from types import SimpleNamespace
import re


def code():return sha(Path(__file__).read_bytes()+(synthesis()+gate()).encode())


def emit(src,tag,index):
    top,mod=module(src)
    orig=Compiler(mod).run()
    c=list(groups(mod,orig))[index]
    task=Task.recover(Word(orig,c,cap=500000))
    a,b,d,e,f=tag.split('.')
    require(a in ('empty','repeat','xor') and b in ('0','1') and d in ('joint','separate')
            and e in ('linear','bk','sk','ks') and f in ('mux','generate'),'grammar')
    opt=SimpleNamespace(policy=[a],phase=[int(b)],supply=[d],tree=[e],path=[f])
    name,m,x,net,policy=next(default(task,opt,library()))
    require(name==tag,'recipe')
    g,q=install(mod,task,m,x,net,policy)
    text=g.verilog(top,mod['ports'],recover=False).encode()
    return top,text,dict(verification=q,program=tag,index=index,graph=sha(g.binary()),
                          source=sha(src),candidate=sha(text),engine=code(),size=g.score())


def main(a):
    require(re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_.-]+',a.tag) and '..' not in a.tag,'tag')
    seen=False
    for name,src in sources(a):
        seen=True
        t=cpu()
        if a.external:
            top=module(src)[0]
            text=a.external.read_bytes()
            require(sha(text)==a.digest,'different candidate')
            note=dict(candidate=a.digest,external=True,engine=code())
        else:top,text,note=emit(src,a.tag,a.index)
        print('candidate',name,a.tag,note.get('size'),sha(text),cpu()-t,flush=True)
        measure(a,SimpleNamespace(top=top),src,text,note,name)
    require(seen,'no input')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','platform','out'):p.add_argument(k,type=Path)
    p.add_argument('--tag',required=True)
    p.add_argument('--external',type=Path)
    p.add_argument('--digest')
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--reference',choices=MAPS,default='abc')
    p.add_argument('--side',type=int,required=True)
    main(p.parse_args())
