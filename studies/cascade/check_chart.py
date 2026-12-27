from chart import Graph,Chart,require,Counter,random,time


def graph(n,mode):
    g=Graph(n*2)
    left=list(range(2,2*n+1,2))
    right=list(range(2*n+2,4*n+1,2))
    carry=0
    equal=1
    for j,(a,b) in enumerate(zip(left,right)):
        p=g.XOR(a,b)
        if mode=='sum':g.out.append(g.XOR(carry,p))
        if mode=='mixed' and j%4==0:g.out.append(g.OR(carry,p))
        equal=g.AND(equal,p^1)
        carry=g.OR(g.AND(a,b^int(mode!='sum')),g.AND(carry,p if mode=='sum' else p^1))
    g.out.append(carry)
    if mode!='sum':g.out.append(equal)
    return g.prune(),tuple(v>>1 for pair in zip(left,right) for v in pair)


def test(compact=True):
    for n in (3,6,12,24,32):
        for mode in ('sum','relation','mixed'):
            g,order=graph(n,mode)
            start=time.process_time()
            try:
                cfg=dict(style='stream',profile='compact',boundaries=range(2,2*n,2)) if compact else {}
                a=Chart(g,order,audit=True,**cfg)
            except ValueError as e:
                if 'cap' not in str(e):raise
                print('cap',n,mode,str(e),round(time.process_time()-start,3),flush=True)
                continue
            rng=random.Random(39)
            costs=[]
            first=a.baseline()
            for p in [first,a.baseline('depth'),a.baseline(prior=first)]+[
                    [rng.randrange(len(a.candidates[x])) for x in a.order] for _ in range(3)]:
                h,record=a.realize(p)
                costs.append((record['price'],record['aig'],record['depth']))
            print(n,mode,dict(a.stats),costs[:3],round(time.process_time()-start,3),flush=True)
    print('checked')


if __name__=='__main__':test()
