"""Regenerate a sealed joint-output implementation and recheck the RTL."""
from surfaces import (recover,plans,compile_graph,library,base,cells,random,
          raw,sha,require,sources,Path,argparse,json,cpu,code as builder)
from native import measure,MAPS,code as protocol
from types import SimpleNamespace
import re


def code():return sha(Path(__file__).read_bytes()+(builder()+protocol()).encode())


def generate(src,record,a):
    require(record['parent']==sha(src) and record['engine']==builder(),'unrecognized subject')
    tag,tree,method=a.tag.rsplit('.',2)
    s=recover(src,record['main'],record['other'])
    b,x=next((b,x) for k,b,x in plans(s,library(),a.take,a.styles) if k==tag)
    net=base(len(s.primary.word.c.result)-1,tree)
    schedule=cells(net,method,random.Random(270))
    g,q=compile_graph(s,b,net,schedule,x)
    ref=record['plans'][a.tag]
    require(sha(g.binary())==ref['graph'] and raw(q)==raw(ref['proof']),'changed circuit')
    text=g.verilog(s.top,s.mod['ports'],recover=False).encode()
    return s.top,text,dict(engine=code(),tag=a.tag,graph=sha(g.binary()),score=g.score(),
                           proof=q,source=sha(src),candidate=sha(text))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','platform','screens','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--styles',nargs='+',default=['free','blank','steady'])
    p.add_argument('--take',type=int,default=1)
    p.add_argument('--tag',required=True)
    p.add_argument('--reference',choices=MAPS,default='abc')
    p.add_argument('--side',type=int,required=True)
    a=p.parse_args()
    require(re.fullmatch(r'(free|blank|steady)\.\d+\.(solo|\d+)\.(bk|sk|linear|ks)\.(mux|generate)',a.tag),
            'bad program')
    seen=set()
    for name,src in sources(a):
        seen.add(name)
        t=cpu()
        rec=json.loads((a.screens/(name+'.json')).read_bytes())
        top,text,proof=generate(src,rec,a)
        print('circuit',name,proof['score'],proof['candidate'],cpu()-t,flush=True)
        measure(a,SimpleNamespace(top=top),src,text,proof,name)
    require(seen==set(a.only),'unknown subject')
