"""Write independently encoded control words into disjoint vector cuts."""
from pathlib import Path
from unittest.mock import patch
import slices
from slices import choose,check,load,sha
from address import Domain,finish
from quotient import buckets,word,paint,guide,Graph,verify,revision
from alternatives import summary,risk
import numpy as np
import time
import argparse


def version():
    return sha(Path(__file__).read_bytes()+(slices.fingerprint()+revision()).encode())


def compile_region(region,partition,encoder,controller,index=0):
    t=region.table
    g=Graph(t.selectors+t.inputs)
    g.out=[None]*t.width
    cache={}
    decisions=[]
    for lanes in buckets(t,partition):
        base=word(t,lanes,'wire')
        codes=None
        w=base
        if base.bits and isinstance(encoder,str):
            w=word(t,lanes,encoder)
        elif base.bits:
            from assembler import generate
            from tablegen import Table
            d=Domain(Table(base.bits,t.inputs,base.data))
            codes,_=generate(encoder,d)
            w=d.assign(codes)
            w.live=base.live
            w.lanes=lanes
        if isinstance(controller,str):
            moves,steps=guide(w,t.inputs,controller,None,index)
        else:moves,steps=guide(w,t.inputs,'choice',controller,index)
        values=paint(g,t,w,moves,cache)
        for i,v in zip(lanes,values,strict=True):
            check(g.out[i] is None,'duplicate root')
            g.out[i]=v
        decisions.append(dict(ids=lanes,word=codes,moves=moves,steps=steps,live=w.live,predicates=w.decode))
    check(None not in g.out,'incomplete region')
    return verify(t,g.prune()),decisions


def integrate(graph,regions,implementations):
    # splice() calls the independent verifier on these freshly compiled
    # circuits before any node enters the enclosing graph.
    with patch.object(slices,'emit',lambda table,realization:realization):
        return slices.splice(graph,regions,implementations)


def generate(graph,regions,partition,encoder,controller,index=0):
    implementation=[]
    decisions=[]
    for r in regions:
        g,steps=compile_region(r,partition,encoder,controller,index)
        implementation.append(g)
        decisions.append(steps)
    return integrate(graph,regions,implementation),decisions


def portfolio():
    return [('together','wire'),('together','dense'),('together','project'),('together','spatial'),
            ('together','explicit'),('support','wire'),('support','dense'),('support','explicit'),
            ('sharing','dense'),('economy','spatial')]


def screen(folder):
    start=time.process_time()
    for file in sorted(folder.glob('*.aig')):
        g=load(file)
        reg,_=choose(g)
        if not reg:continue
        rows=[]
        for partition,encoding in portfolio():
            q,steps=generate(g,reg,partition,encoding,'axial')
            v=summary(q)
            rows.append((risk(v),v['size'],partition,encoding))
        print(file.stem,g.score()[0],rows[0][1],min(rows),round(time.process_time()-start,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    screen(p.parse_args().folder)
