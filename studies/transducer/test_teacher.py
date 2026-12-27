"""Compare code decisions, the generated RTL graph and the hidden program."""
from oracle import (optimum,menus,algebra,construct,sha,require,Counter,time,raw,random)
from machines import raw_chain,direct,truth_digest,specification,extract,digest,FAMILIES
from check_states import simulate


def check():
    rng=random.Random(747)
    rows=Counter()
    tick=time.process_time()
    for family in FAMILIES['train']:
        for k in range(10):
            params=specification(family,k)
            c=raw_chain(*params)
            book=menus(c,32,17+k)
            stats=algebra(c,book)
            plan=[x[i] for x,i in zip(book,stats['plan'],strict=True)]
            g,r=construct(c,plan)
            require(r['units']==stats['optimal'],'teacher mismatch')
            rebuilt=extract(g,[t.inputs for t in c.stages])
            # Re-extraction may emit a constant or an early bit sooner.
            # Check functional identity after erasing symbol boundaries.
            require(truth_digest(c)==truth_digest(rebuilt),'relation digest')
            for _ in range(16):
                value=rng.getrandbits(c.pins)
                require(direct(params,value)==simulate(g,value)==c.simulate(value)
                        ==rebuilt.simulate(value),'transition')
            rows.update(n=1,standard=min(stats['standard'].values()),binary=stats['standard']['binary'],
                        greedy=stats['greedy'],optimal=stats['optimal'],forced=stats['forced'],
                        gain=int(stats['greedy']>stats['optimal']))
    print('PASS',dict(rows),time.process_time()-tick)


if __name__=='__main__':check()
