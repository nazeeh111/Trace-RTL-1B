"""Measure a strong schedule search plus two greedy strategies.

The proposal pool and all rankings here depend on the circuit only.
The cache can reuse previously measured identical graphs after the
program is frozen and independently replayed.
"""
from oracle import (plans,greedy,lookup,db_open,revision,read,sha,Path,check)
from collect_bus import cfg,open_db,collect,parser,raw


def order(candidates):
    ranked=sorted(candidates)
    plain=[(v,p) for v,p in ranked if p[0][1]==0]
    affine=[(v,p) for v,p in ranked if p[0][1]!=0]
    return plain,affine,ranked


def controls(t,candidates):
    plain,affine,ranked=order(candidates)
    out={}
    for key,seq,size in [('axis',plain,3),('lift',ranked,3),('tilted',affine,2)]:
        for j,(v,plan) in enumerate(seq[:size]):out[f'{key}-{j}']=plan
    out['greedy']=greedy(t.data)[1]
    out['plain']=greedy(t.data,False)[1]
    return out


def settings(book):
    return dict(**cfg(book),search=revision(),rivals=sha(Path(__file__).read_bytes()))


def run(a):
    book=read(a.book)
    oracle=db_open(a.search,book)
    previous=open_db(a.previous)
    setup=previous.execute('select content from setup where idx=0').fetchone()
    check(setup and setup[0]==raw(cfg(book)),'measurement binding')
    out=open_db(a.db,settings(book))
    def generate(t):
        found=lookup(oracle,{'hash':t.digest()})
        check(found is not None,'programs not cached')
        return controls(t,plans(found))
    collect(out,book,a.part,a.limit,a.lane,a.lanes,generate,previous)


if __name__=='__main__':
    p=parser()
    p.add_argument('search',type=Path)
    p.add_argument('previous',type=Path)
    run(p.parse_args())
