"""Independently re-evaluate traces and both mixed implementations."""
from conflict import (load,Path,instance,library,identify,quartet,argparse,Counter,
                      Search,require,time)


def main(a):
    book=load(a.book)
    lib=library()
    start=time.process_time()
    out=Counter()
    for k in ('selection','train'):
        for i,row in enumerate(book['parts'][k][:a.limit]):
            c=instance(row)
            q=identify(c,lib)
            out.update(parents=1)
            if not q:continue
            data,pool=quartet(c,1,q,lib)
            require(data['supply']['adapter']==data['use']['adapter']!=0,'different adapters')
            for key in ('local','joint'):
                trail=q[key]
                forced=next(t['phase'] for t in trail if t['group']==q['group'])
                dp=Search(c,'exact',lib,7500000)
                u=q['group']
                dp.domains[u]=dp.domains[u][dp.domains[u]==forced]
                # Forbid any split crossing the forced edge without
                # selecting it. Groups wholly outside U remain free.
                for v in sorted(dp.domains):
                    if v!=u and v&u and v&u!=v and v&u!=u:continue
                    if v in dp.c.splits:
                        pairs=[(x,y) for x,y in dp.c.splits[v] if x in dp.cost and y in dp.cost]
                        if not pairs:continue
                        dp.cuts=lambda branch:pairs
                    dp.step(v)
                expected=sum(t['bill'] for t in trail)
                require(dp.cost[c.root][0]==expected,'constrained recurrence')
            out.update(conflicts=1,graphs=len(pool))
        print(k,dict(out),round(time.process_time()-start,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('--limit',type=int)
    main(p.parse_args())
