"""Independent source, netlist and routed checks on a development program."""
from processor_shift import (recover,reconstruct,code as direct,evaluator as processor,raw,sha,json,
                    require,library,Path,verify,sources,argparse)
from paired_layout import measure_pair,MAPS,code as evaluator
import re


def code():return sha(Path(__file__).read_bytes()+(direct()+evaluator()).encode())


def generate(src,q,tag):
    require(q['cfg']['engine']==direct(),'changed engine')
    cfg=q['cfg']['inputs']
    require(cfg['source']==sha(src) and cfg.get('processor',cfg['code'])==processor(),'changed input')
    s=recover(src,cfg['main'],cfg['other'])
    note=q['actions'][tag]
    g=reconstruct(s,note,library())
    proof=verify(s,g)
    require(sha(g.binary())==note['graph'] and raw(proof)==raw(note['proof']),'changed circuit')
    text=g.verilog(s.top,s.mod['ports'],recover=False).encode()
    require(sha(text)==note['text'],'wrong RTL')
    return s.top,text,dict(program=note['program'],tree=note['tree'],engine=code(),tag=tag,graph=note['graph'],score=g.score(),
               proof=proof,source=sha(src),candidate=sha(text),config=sha(raw(cfg)),
               actions=note['path'],seal=note['seal'])


def main(a):
    for label in (a.original,a.tag):
        require(re.fullmatch(r'[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*',label),'tag')
    seen=set()
    for name,src in sources(a):
        seen.add(name)
        q=json.loads((a.screens/(name+'.json')).read_bytes())
        top,text,note=generate(src,q,a.tag)
        print(name,a.tag,note['candidate'],flush=True)
        measure_pair(a,src,name,top,text,note)
    require(seen==set(a.only),'unknown subject')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','platform','screens','reference_root','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--original',required=True)
    p.add_argument('--reference',choices=MAPS,default='abc')
    p.add_argument('--side',type=int,required=True)
    p.add_argument('--seconds',type=int,default=2400)
    main(p.parse_args())

