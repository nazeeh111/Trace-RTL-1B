"""Audit rounding and local descent on identical legal sets.

The baseline has the same graph, masks, catalogue, descent and tie
breakers as the trained model. Measure the contribution of inference
before spending any budget choosing geometry or invoking a mapper.
"""
from master import (torch,np,random,argparse,restore,load,Path,Relation,
         library,STYLES,SHAPES,ORDERS,costs,low,design,domains,factor,sha,
         raw,require,fixed,expectation,maximize,table,discrete,read_model,
         cpu,time,Counter,write,resource,defaultdict)
from basis import equivalence
from hard import emit,round_down
from field import free
from paths import composition,score


def refine(labels,allowed,cost,order,sweeps=3):
    # Best response for a whole mode. Holding every other mode fixed,
    # the price for each column is a 16-element vector. The four columns
    # are conditionally separable given one of the 64 possible centers.
    n=len(labels)
    x=torch.tensor(labels,dtype=torch.long)
    used=1<<(x&15)
    path=[int(discrete(x[None],cost)[0])]
    require(sorted(order)==list(range(n)),'order')
    for epoch in range(sweeps):
        edits=0
        for i in order:
            other=((used[None,:,:]&(1<<torch.arange(16))[:,None,None])!=0)
            other[:,i]=False
            selected=(other.any(1).long()<<torch.arange(16)[:,None]).sum(0)
            prices=cost[selected[:,None]|(1<<torch.arange(16))]
            fields=prices[None,1:].expand(64,-1,-1).masked_fill(~allowed[i],1000000)
            response,token=fields.min(-1)
            combined=prices[0].repeat(4)+response.sum(-1)
            key=int(combined.argmin())
            after=int(combined[key])
            require(after<=path[-1],'invalid coordinate minimization')
            if after<path[-1]:
                x[i,0]=key
                x[i,1:]=token[key]
                used[i]=1<<(x[i]&15)
                edits+=1
                path.append(after)
        if edits==0:break
    require(int(discrete(x[None],cost)[0])==path[-1],'price mismatch')
    return x.tolist(),path


def greedy(r,lib,shape):
    values,idx,w=r.solve(lib,[shape+o for o in ORDERS])
    j=int(values.argmin())
    masks=tuple(map(int,costs(lib)[0][idx[j]]))
    codes=tuple(map(low,map(int,w[j])))
    return [[k,*q[1:]] for k,q in zip(codes,r.bind(shape,masks,codes),strict=True)]


def layout(row,lib,pick='base'):
    rng=random.Random('synth.1.'+pick+row['digest'])
    values=restore(row)
    r=Relation(values,rng.choice(STYLES))
    shape=rng.choice(SHAPES)
    x=torch.from_numpy(design(values,row['width'],r,shape))[None]
    allowed=factor(torch.from_numpy(domains(r,shape).astype(np.int32))[None])
    return r,shape,x,allowed


def run(net,x,allowed):
    if net=='uniform':
        t=torch.zeros_like(x)
        return t,free(t,allowed)[0]
    if type(net)==int:return fixed(x,allowed,rounds=net)[:2]
    return net(x,allowed)[:2]


def case(row,nets,a,lib,tariff):
    r,shape,x,allowed=layout(row,lib)
    order=list(range(r.n))
    pool={}
    scores={}
    legal=allowed[0][0].bool()
    def evaluate(name,labels,soft,t):
        prepare=cpu()-t
        t0=cpu()
        final,path=refine(labels,legal,tariff,order,a.sweeps)
        end=cpu()
        block=emit(r,lib,shape,final)
        g=block.graph(row['width'],'bk')
        key=sha(g.binary())
        pool[key]=g
        scores[name]=dict(before=path[0],after=path[-1],steps=len(path)-1,expected=soft,
                proposal=prepare,descent=end-t0,price=score(composition(block,row['width'])),
                size=g.score(),graph=key)
    t=cpu()
    evaluate('order24',greedy(r,lib,shape),None,t)
    for k,net in nets.items():
        t=cpu()
        logits,p=run(net,x,allowed)
        soft=float(expectation(p).sum())
        t_d=cpu()-t
        if net!='uniform':
            t=cpu()-t_d
            evaluate(k+'.map',maximize(logits.clamp(-16,16),allowed)[0].tolist(),soft,t)
        t=cpu()-t_d
        labels,path=round_down(p[0],legal,order)
        require(abs(path[-1]-int(discrete(torch.tensor([labels]),tariff)[0]))<1.e-6,'end')
        evaluate(k+'.bound',labels,soft,t)
    nodes=equivalence(row,pool)
    return dict(digest=row['digest'],style=r.style,shape=shape,scores=scores,nodes=nodes)


def report(rows):
    out=defaultdict(Counter)
    for r in rows:
        ref=r['scores']['order24']
        for k,v in r['scores'].items():
            out[k].update(n=1,beats=int(v['before']<ref['before']),wins=int(v['after']<ref['after']),
                    same=int(v['after']==ref['after']),changes=int(v['graph']!=ref['graph']),
                    gates=v['size'][0],**{f:v[f] for f in ('proposal','descent','before','after','price')})
    for k,v in out.items():
        print(k,*[round(v[f]/v['n'],3) for f in ('before','after','price','gates')],
              *(v[f] for f in ('beats','wins','same','changes','n')),
              *(round(v[f],3) for f in ('proposal','descent')),flush=True)


@torch.no_grad()
def main(a):
    torch.set_num_threads(1)
    book=load(a.book)
    lib=library()
    price=table(lib.cost)
    nets={'uniform':'uniform','fixed':2,'long':10}
    meta={}
    cost=cpu()
    start=time.monotonic()
    for spec in a.net:
        tag,f=spec.split('=',1)
        path=Path(f)
        nets[tag],config=read_model(path)
        meta[tag]=sha(path.read_bytes())
    rows=[]
    for row in book['parts']['selection'][a.start:a.end]:
        rows.append(case(row,nets,a,lib,price))
        if len(rows)%32==0:print(len(rows),round(cpu()-cost,2),flush=True)
    report(rows)
    write(a.output,dict(version=sha(Path(__file__).read_bytes()),net=meta,start=a.start,
               end=a.end,sweeps=a.sweeps,cpu=cpu()-cost,wall=time.monotonic()-start,
               peak_kib=resource.getrusage(0).ru_maxrss,rows=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','output'):p.add_argument(k,type=Path)
    p.add_argument('--net',action='append',default=[])
    for k,v in dict(start=0,end=96,sweeps=3).items():p.add_argument('--'+k,type=int,default=v)
    main(p.parse_args())
