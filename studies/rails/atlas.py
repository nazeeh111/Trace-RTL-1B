"""Check decoded gates with a truth-table evaluator independent of the writer.

All labels are relabelings of the same three-element transition monoid.
No sample here is counted as an independent processor. A failed decode
falls back to the deterministic tree witness in comparisons.
"""
from algebra import (Path,CODES,Cell,synthesize,Graph,sha,raw,Counter,json,np,time,cpu,
             itertools,require,argparse,resource,VARIABLES,code as reference)
import gzip
from functools import lru_cache
from dataclasses import asdict


def code():return sha(Path(__file__).read_bytes()+reference().encode())


def verify(abc,t):
    a,b,c=abc
    slots=list(VARIABLES)
    def load(k):
        require(-2<=k<2*len(slots),'signed root')
        return (slots[k//2] if k>=0 else 0)^(65535 if k&1 else 0)
    for i,j,q in t['gates']:
        require(0<=i<j<len(slots) and 0<=q<=4,'illegal gate')
        x,y=slots[i],slots[j]
        if q==4:v=x^y
        else:v=(x^(65535 if q&1 else 0))&(y^(65535 if q&2 else 0))
        slots.append(v)
    u,v=map(load,t['roots'])
    # Independent AIG emitted by the writer. No call to its interpreter.
    xs=[0,*VARIABLES]
    heights=[0]*len(xs)
    def bit(i):
        require(0<=i<2*len(xs),'bad AIG reference')
        return xs[i//2]^(65535 if i&1 else 0)
    for l,r in t['bits']:
        xs.append(bit(l)&bit(r))
        heights.append(1+max(heights[l//2],heights[r//2]))
    require((u,v)==tuple(map(bit,t['outputs'])),'inconsistent encoding')
    depth=max(heights[i//2] for i in t['outputs'])
    require(t['score']==[len(t['bits']),depth],'invalid size')
    k=Cell((a,b),c,tuple(t['outputs']),len(t['bits']),depth,tuple(map(tuple,t['bits'])))
    k.check()
    return k


def read(path,count=738):
    out={}
    costs=Counter()
    visits=Counter()
    config=None
    labels=[''.join(str(q) if q>=0 else '-' for q in v) for v in CODES]
    for f in sorted(path.glob('*.json'),key=lambda k:int(k.stem)):
        data=json.loads(f.read_bytes())
        if config is None:config=data['config']
        require(data['config']==config and labels==config['labels'],'different settings')
        costs.update(cpu=data['cpu'],wall=data['wall'],expanded=data['stats'].get('expanded',0))
        visits.update(data['experts'])
        for v in data['rows']:
            key=tuple(v['label'])
            require(key not in out,'repeated relation')
            pool=tuple(verify(key,z) for z in v['proposals'])
            require(bool(pool)==(v['winner'] is not None),'lost solution')
            out[key]=(pool,v['winner'])
    expect=[p for p in itertools.product(range(10),range(9),range(10)) if (p[0]==9)==(p[2]==9)]
    require(list(out)==expect[:count],'incomplete universe')
    return out,dict(config=config,visits=dict(visits),costs=dict(costs))


def choose(pool,method):
    entries,winner=pool
    if not entries:return
    if method=='first':return entries[0]
    if method=='phase':return entries[winner]
    require(method=='size','selection')
    return min(entries,key=lambda v:(v.size,v.depth))


def stats(method,table):
    stats=Counter()
    for label,choices in table.items():
        control=synthesize(*label)
        net=choose(choices,method)
        q=net or control
        stats.update(n=1,success=int(net is not None),generated=len(choices[0]),
                 changed=int(q!=control),gates=q.size,baseline=control.size,
                 depth=q.depth,refdepth=control.depth,
                 strict=int(q.size<control.size),worse=int(q.size>control.size),
                 accepted=min(control.size,q.size))
    return dict(stats)


def main(a):
    t=cpu()
    summary={}
    groups={}
    for path in a.paths:
        records,meta=read(path,a.count)
        name=meta['config']['method']
        require(name not in summary,'duplicate')
        by={k:stats(k,records) for k in ('first','phase','size')}
        print(name,len(meta['visits']),sum(meta['visits'].values()),round(meta['costs']['cpu'],3),by,flush=True)
        summary[name]=dict(meta=meta,metrics=by)
        groups[name]=records
    diffs={}
    if 'conditional' in groups:
        primary=groups['conditional']
        for other,q in groups.items():
            counts=Counter()
            for tp in q:
                left=choose(primary[tp],'size') or synthesize(*tp)
                right=choose(q[tp],'size') or synthesize(*tp)
                counts.update(win=int(left.size<right.size),loss=int(left.size>right.size),
                       changes=int(left!=right),delta=right.size-left.size)
            diffs[other]=dict(counts)
    print('diff',diffs)
    out=dict(engine=code(),groups=summary,differences=diffs,cpu=cpu()-t,
                 peak_kib=resource.getrusage(0).ru_maxrss)
    a.out.write_bytes(raw(out)+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('paths',nargs='+',type=Path)
    p.add_argument('--count',type=int,default=738)
    main(p.parse_args())
