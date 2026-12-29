"""Price complete programs where a shifter supplies an operand to the ALU."""
from residual_bus import generate,code as residual
from cpu_lane import (code as processor,operator,combine,methods,Path,sha,json,raw,stamp,cpu,require,
             sources,rtl,verify,write,measure,module,discover,time,resource,library,gc,argparse)


def code():return sha(Path(__file__).read_bytes()+(residual()+processor()).encode())


def constructions(d,lib,a):
    nets=dict(methods(d.k))
    seen=set()
    for k in a.codes:
        for method in a.scheme:
            for op in a.join:
                for b,record in generate(d,lib,k,op,method,a.cap):
                    if b.identity in seen:continue
                    seen.add(b.identity)
                    for name in a.network:
                        net=nets[name]
                        for order in (a.order if op in ('xor','eq') else ['fast']):
                            for tap in (a.tap if not all(b.active) else ['first']):
                                i={'first':0,'middle':net.depth()//2,'end':net.depth()}[tap]
                                yield '.'.join(map(str,(k,method,op,record['instruction'],name,order,tap))),\
                                     b,net,(a.tree,order,i),record


def run(a):
    lib=library()
    a.out.mkdir(exist_ok=True,parents=True)
    for name,src in sources(a):
        t=cpu()
        wall=time.monotonic()
        top,mod=module(src)
        rec,proof=next(discover(top,mod))
        d=operator(rec)
        file=a.out/(name+'.json')
        cfg=dict(engine=code(),source=sha(src),contract=proof,identity=sha(raw(rec.material())),
             choices={k:v for k,v in vars(a).items() if k not in ('inputs','out','map','only')},setup=stamp())
        r=dict(cfg=cfg,actions={},metrics={},failed={})
        if file.exists():
            old=json.loads(file.read_bytes())
            require(raw(cfg)==raw(old['cfg']),'different request')
            r['metrics']=old['metrics']
        print(name,d.w,rec.subject.primary.profile(),flush=True)
        proofs={}
        for tag,b,net,order,record in constructions(d,lib,a):
            g,alias=combine(rec,b,net,order)
            h=sha(g.binary())
            print(name,tag,h[:10],g.score(),record['price'],record['transport'],flush=True)
            if h not in proofs:
                try:valid=verify(rec.subject,g)
                except (ArithmeticError,ValueError) as e:
                    r['failed'][tag]=str(e)[:95]
                    print('reject',tag,str(e)[:95],flush=True)
                    continue
                proofs[h]=valid
            text=rtl(rec.subject,g)
            r['actions'][tag]=dict(graph=h,rtl=sha(text),score=g.score(),order=order,proof=proofs[h],
                                aliases=alias,model=record)
            r.update(seal=sha(raw([r['actions'],r['failed']])),cpu=cpu()-t,
                     wall=time.monotonic()-wall,peak=resource.getrusage(0).ru_maxrss)
            write(file,r)
            if a.map and h not in r['metrics']:
                v=measure(text,top)
                print('price',h[:10],v.get('area'),v.get('slack'),v.get('error'),round(cpu()-t,3),flush=True)
                r['metrics'][h]=v
                write(file,r)
        r.update(cpu=cpu()-t,wall=time.monotonic()-wall,peak=resource.getrusage(0).ru_maxrss)
        write(file,r)
        print(name,'done',len(proofs),len(r['failed']),round(r['cpu'],3),flush=True)
        gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--map',action='store_true')
    p.add_argument('--cap',type=int,default=1)
    p.add_argument('--tree',default='bk')
    p.add_argument('--codes',type=int,nargs='+',default=[2,0])
    p.add_argument('--scheme',nargs='+',default=['full','individual','state'])
    p.add_argument('--join',nargs='+',default=['xor','or','and'])
    p.add_argument('--network',nargs='+',default=['rotate1.3','reverse0'])
    p.add_argument('--order',nargs='+',default=['fast','late'])
    p.add_argument('--tap',nargs='+',default=['first'])
    run(p.parse_args())

