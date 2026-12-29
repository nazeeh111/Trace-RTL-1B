"""Reissue one precommitted program and reconstruct two SCR1 layouts."""
from deploy_trellis import (Path,argparse,torch,require,actors,sha,raw,stamp,json,library,
                    module,discover,verify,rtl,Assembly,operator,sources,descriptors,code as screen)
from paired_layout import measure_pair,code as layout,MAPS
from types import SimpleNamespace
import re


def code():return sha(Path(__file__).read_bytes()+(layout()+screen()).encode())


def recover(src,q,weights,tag):
    method,n=tag.split('.')
    c=q['cfg']
    models,setup=actors(weights)
    top,mod=module(src)
    rec,proof=next(discover(top,mod))
    d=operator(rec)
    lib=library()
    require(c['source']==sha(src) and c['contract']==proof and c['identity']==sha(raw(rec.material()))
        and c['engine']==screen() and c['models']==setup and c['technology']==stamp(),'different subject')
    par=Assembly.synth(d,lib,c['style'],False,c['tree'])
    flow=Assembly.synth(d,lib,c['style'],True,c['tree'])
    decision,fees,pool=descriptors(d,par,flow,models,SimpleNamespace(**c),rec)
    require(sha(raw(decision))==c['seal'] and raw(decision)==raw(q['decisions']),'different policy')
    r=decision[method][int(n)-1]
    h=r['graph']
    evidence=verify(rec.subject,pool[h])
    text=rtl(rec.subject,pool[h])
    received=q['checks'][h]
    m=q['metrics'][h]
    require(received['checked']=='proved' and raw(evidence)==raw(received['proof']) and
            sha(text)==received['rtl'] and m['slack']>=0,'unverified screen')
    return top,text,dict(choices=r,source=sha(src),tag=tag,graph=h,proof=evidence,
           config=sha(raw(c)),candidate=sha(text),engine=code(),mapped=m['sha'])


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_]*\.[123]',a.tag) and
        re.fullmatch(r'[a-zA-Z0-9]+(?:\.[a-zA-Z0-9]+)*',a.original),'bad identity')
    seen=[]
    for name,src in sources(a):
        q=json.loads((a.screens/(name+'.json')).read_bytes())
        top,text,note=recover(src,q,a.weights,a.tag)
        print(name,a.tag,note['candidate'],note['graph'],flush=True)
        measure_pair(a,src,name,top,text,note)
        seen.append(name)
    require(sorted(seen)==sorted(a.only),'missing input')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','platform','screens','reference_root','out'):p.add_argument(k,type=Path)
    p.add_argument('--weights',action='append',nargs=2,required=True)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--original',required=True)
    p.add_argument('--reference',choices=MAPS,default='abc')
    p.add_argument('--side',type=int,required=True)
    p.add_argument('--seconds',type=int,default=3600)
    run(p.parse_args())
