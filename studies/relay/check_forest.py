"""Differential tests for prefix construction and arbitrary cell masks."""
from check_relay import (raw_chain,direct,specifications,SPLIT,split_code,simulate,Universe,
                         full,random,build)
from forest import (base,Network,catalogue,Scheme,Counter,require,materialize,restore,
                    uniform,time,runs)


def check():
    t=time.process_time()
    outcomes=Counter()
    rng=random.Random(129628)
    for j in range(28):
        for key in SPLIT['train']:
            obj=specifications(key,j)
            c=raw_chain(*obj)
            for seq in ([full(m) for m in c.sizes],[split_code(m,rng) for m in c.sizes]):
                segments=runs(c,seq)
                if not segments:continue
                u=Universe(c.order,cap=300000)
                original=build(c,seq,'serial')[0]
                truth=u.load(original)
                for mode in ['mux','or','or!','apply','join!','random','random']:
                    rules={}
                    for i,k in segments.items():
                        opts=list(catalogue(len(k)).values())
                        graph=rng.choice(opts)
                        if mode=='random':
                            mask=tuple(v for v in uniform(graph,'or').disjoint if rng.randrange(2))
                            s=Scheme(graph,rng.randrange(2),mask)
                        else:s=uniform(graph,mode)
                        rules[i]=restore(s.freeze())
                        outcomes['steps']+=graph.n
                        outcomes['skip']+=len(graph.parts)-graph.n
                    g,_=materialize(c,seq,rules)
                    require(u.load(g)==truth,'replacement mismatch')
                    outcomes['proof']+=1
                    for trial in range(5):
                        word=rng.getrandbits(c.pins)
                        require(direct(obj,word)==simulate(g,word),'concrete failure')
                        outcomes['tests']+=1
    require(outcomes['skip']>0,'no nontrivial skips')
    print('PASS',dict(outcomes),round(time.process_time()-t,3))


if __name__=='__main__':check()
