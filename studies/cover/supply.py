"""Inject verified peers and optionally untrusted candidate logic into a signed cover.

Interfaces and outputs come solely from the first, trusted parent. A supply
bank can contain arbitrary extraneous functions. Cross-graph literals are
substitutable only after proof in the signed arena. Demand at the outputs
chooses which new gates, if any, survive extraction.
"""
from actions import (Graph, Network, cpu, np, sys, json, Path, check, HERE,
                     compile_choices, digest)
from cost import Schedule
from splice import join, dependence
import collections
import hashlib


def restore_graph(data,n,width):
    check(len(data)<=4_000_000 and data.startswith(b'aig '),'AIGER size')
    head=data.split(b'\n',1)[0].split()
    check(len(head)==6 and int(head[3])==0 and int(head[2])==n and int(head[4])==width
          and n<=int(head[1])<=65535,'AIGER shape')
    g=Graph.load(data,n,width)
    check(g.binary()==data,'graph did not round trip')
    return g


def supply(graph,ports):
    check(graph.n==len(ports.input) and len(ports.output)==len(graph.out),'dimensions')
    a=Network.__new__(Network)
    a.input=ports.input
    a.output=ports.output
    a.g=graph
    a.source=0
    a.roots=tuple(graph.out)
    a.choices=compile_choices(graph)
    a.n=len(a.choices)
    a.count=sum(map(len,a.choices))
    a.seed=[0]*a.n
    check(a.count>0 and a.count<=500000,'hypergraph too large')
    a.seed=Schedule(a).update(a.seed,2,power=.75)[1].tolist()
    return a


def include(networks,suppliers):
    """Supply-only peers are never additional charged reference implementations."""
    check(networks and len(suppliers)<=12,'parent count')
    extras=[supply(g,networks[0]) for g in suppliers]
    check(sum(z.count for z in networks+extras)<=900000,'graph storage')
    a,report=join(networks+extras)
    parents=len(networks)
    # Allow all downstream synthesis choices, but retain the same initial
    # anchors for the model and non-neural controls.
    a.anchors=a.anchors[:parents]
    a.base_mask=(1<<parents)-1
    a.external=sum(not (bits&a.base_mask) for row in a.origin for bits in row if bits)
    check(a.count<=500000 and a.n<=65000,'decision size')
    report.update(parents=parents,suppliers=len(extras),novel=a.external)
    return a,report


def used(a,plan):
    v,count=a.walk(plan)
    origins=collections.Counter()
    for i in range(1,a.n):
        if count[2*i]+count[2*i+1]:
            m=a.origin[i][plan[i]]
            if m:origins[m]+=1
    return dict(area=v,used_new=sum(n for m,n in origins.items() if not m&a.base_mask),
                used_total=sum(origins.values()),origin=dict(origins))


def read_file(folder,expected):
    path=Path(folder)
    meta=json.loads((path/'stats.json').read_bytes())
    binary=(path/'suppliers.aig').read_bytes()
    check(digest(path/'suppliers.aig')==meta['result'] and
          meta['source']==hashlib.sha256(expected.binary()).hexdigest(),'proposal identity')
    g=restore_graph(binary,expected.n,len(expected.out))
    return g,meta


def safety(size):
    """Inject valid and deliberately corrupt functions. Only prove exchanges."""
    from check import net, table
    import random
    rng=random.Random(913)
    trials=total=additional=0
    t=cpu()
    for j in range(size):
        source=net(j,8+j%6)
        a=Network(source)
        spec=table(source)
        for flip in (0,1):
            g=Graph(a.g.n)
            for x,y in a.g.gates[a.g.n+1:]:
                g.add(x,y)
            g.hash={tuple(sorted(pair)):2*i for i,pair in enumerate(g.gates) if pair}
            g.out=[x^flip for x in a.g.out]
            for _ in range(15):
                x,y=rng.sample(range(2,2*len(g.gates)),2)
                g.AND(x,y)
                g.XOR(x,y)
            h=restore_graph(g.binary(),g.n,len(g.out))
            z,report=include([a],[h])
            additional+=report['novel']
            s=Schedule(z)
            for it in range(6):
                plan=np.array([0]+[rng.randrange(len(row)) for row in z.choices[1:]],dtype=np.int32)
                if it%2:plan=s.descend(plan)[1]
                val,_,network=z.walk(plan,True)
                check(table(network)==spec and val==s.verify(plan),'changed behavior')
                trials+=1
                total+=val
    print(json.dumps(dict(programs=trials,source_graphs=size,new_choices=additional,area=total,cpu=cpu()-t)))


if __name__=='__main__':
    safety(int(sys.argv[1]))
