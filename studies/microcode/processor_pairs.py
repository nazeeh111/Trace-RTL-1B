"""A complete joint construction on an inferred processor.

The composer writes a suffix of programmable gates. A separate signed-
literal policy writes two intermediate wires under *joint* constraints.
These programs can recycle any retained subexpression of the third wire.
Decode before seeing tool feedback. Preserve the response of every pin.
"""
from fast_two_wire import client
from two_wire import (prepare,rewrite,Task,Relation,torch,recover,library,raw,sha,Path,code as questions,
                      require,resource,cpu,time,json,argparse,Counter,base,cells,random)
from processor_shift import (reconstruct,combine,verify,movement_cases,rtl,residual,measure,
                 code as lower,sources,recover as subject,write,stamp)
from workloads import identity
from surfaces import module
from emit import inspect
from contextlib import ExitStack


def code():return sha(Path(__file__).read_bytes()+(questions()+lower()).encode())


def finish(s,b,index,lib):
    w=len(s.primary.word.c.result)
    tree_name=('bk','bk','sk')[index]
    tree=base(w-1,tree_name)
    shift=None
    if index==0 and any(row.move for row in s.primary.rows):
        k=w.bit_length()-1
        shift=dict(movement_cases(k)).get('high'+str((k+1)//2))
    pair=logic=None
    if s.side:pair,logic=next(residual(s,b,lib))
    schedule=cells(tree,'mux',random.Random(270))
    g=combine(s,b,tree,schedule,logic,shift)
    return g,dict(tree=tree_name,shift=shift.encode() if shift else None,pair=pair)


def expand(s,lib,net,index,a):
    values=s.side or tuple(t.rule for t in s.modes)
    w=len(s.primary.word.c.result)
    style=('steady','free','blank')[index]
    task=Task(Relation(values,style),lib)
    forms,table=prepare(task,w,net,a)
    info=dict(style=style,tag=identity(values),width=w,questions=len(table),
              modes=len(values),rules=len(set(values)),workload=sha(raw(table)))
    return forms,table,info


def recheck(s,lib,forms,receipt,index):
    t=cpu()
    proposals,info=rewrite(forms,receipt['out'])
    graphs={}
    for label,b in proposals.items():
        g,p=finish(s,b,index,lib)
        h=sha(g.binary())
        info[label].update(p,graph=h,score=g.score())
        graphs[h]=g
    best={}
    for name in forms:
        options=[k for k in proposals if k==name or k.startswith(name+'.')]
        best[name]=min(options,key=lambda k:info[k]['score'])
    proof={}
    keep={}
    for label in list(forms)+list(best.values()):
        h=info[label]['graph']
        if h not in proof:
            g=graphs[h]
            proof[h]=verify(s,g)
            keep[h]=rtl(s,g)
    return dict(choices=info,best=best,proof=proof,cpu=cpu()-t,graphs=len(graphs)),keep


def run(a):
    torch.set_num_threads(1)
    net,info=recover(a.policy)
    lib=library()
    a.out.mkdir(parents=True,exist_ok=True)
    found=set()
    with ExitStack() as stack:
        engines={name:stack.enter_context(client(name,a.beam,a.limit,a.extra,a.cache)) for name in a.models}
        for name,src in sources(a):
            found.add(name)
            t=cpu()
            start=time.monotonic()
            top,mod=module(src)
            s,main,other=next(inspect(mod,top))
            plans={}
            problems={}
            methods={}
            for index in a.index:
                forms,table,v=expand(s,lib,net,index,a)
                plans[index]=forms
                problems.update(table)
                methods[index]=v
            cfg=dict(code=code(),reader=sha(a.policy.read_bytes()),source=sha(src),plans=methods,
                   name=name,main=main,other=other,policies={k:h['cfg'] for k,(h,_) in engines.items()},
                   arms=a.arms,styles=a.styles,maxpins=a.maxpins,middle=a.middle,flow=stamp())
            check=a.out/(name+'.json')
            out=dict(config=cfg,policy={},metrics={})
            if check.exists():
                out=json.loads(check.read_bytes())
                require(raw(cfg)==raw(out['config']),'changed run')
            print(name,main,other,'questions',len(problems),round(cpu()-t,3),flush=True)
            pool={}
            for key,(hello,solve) in engines.items():
                known=out['policy'].get(key)
                response=known['decode'] if known else solve(problems)
                select={}
                for i,forms in plans.items():
                    row,graphs=recheck(s,lib,forms,response,i)
                    select[str(i)]=row
                    pool.update(graphs)
                    if known:
                        previous=known['passes'][str(i)]
                        for field in ('choices','best','proof'):
                            require(raw(previous[field])==raw(row[field]),'changed decision')
                    choices=row['choices']
                    for label,b in row['best'].items():
                        print(i,key,label,b,choices[label]['score'],choices[b]['score'],
                             'cpu',round(response['cpu'],3),round(row['cpu'],3),flush=True)
                if not known:
                    out['policy'][key]=dict(decode=response,passes=select)
                    write(check,out)
            if a.map:
                for k,text in pool.items():
                    if k not in out['metrics']:
                        out['metrics'][k]=dict(source=sha(text),report=measure(text,s.top))
                        write(check,out)
                    r=out['metrics'][k]
                    require(r['source']==sha(text),'wrong reconstruction')
                    z=r['report']
                    print(k[:10],z.get('area'),z.get('slack'),z.get('error',''),flush=True)
            out.update(cpu=cpu()-t,wall=time.monotonic()-start,peak=resource.getrusage(0).ru_maxrss)
            write(check,out)
    require(set(a.only)==found,'missing subject')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('inputs','policy','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--models',nargs='+',default=['contract','disabled','quantized'])
    p.add_argument('--arms',nargs='+',default=['static','catalogue','mapping'])
    p.add_argument('--styles',nargs='+',default=['reuse','factor'])
    p.add_argument('--index',type=int,nargs='+',default=[0])
    p.add_argument('--middle',action='store_true')
    p.add_argument('--map',action='store_true')
    for k,v in dict(maxpins=8,beam=3,limit=7,extra=0,cache=160).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
