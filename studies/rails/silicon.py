"""Embed synthesized internal codes in recovered CPU datapaths.

A learned interpreter may change the gates for a legal state relation,
the code at any internal node, or the prefix network. Only the primary
carry computation is replaced. Rebuild the entire graph and discharge
the BDD obligations for all changed primary outputs. This is a screen.
Publication or deployment still requires a fresh source and netlist
proof, constrained STA, and independent rerun of any claimed layout.
"""
from emitters import (decode_gates,apply,decode_fixed,generate,restore,organize,
                   require,Path,argparse,raw,sha,json,torch,Counter,library,random,
                   Graph,Control,base,cpu,lut,code as synthesis)
from surfaces import (recover,plans,compile_graph,output_adjust,alias,realize,clone,roles,
                 invert,ports,verify,sources,write,outcome,time,resource,code as adapter)
from atlas import read,choose,synthesize
from experiments import Network,unpack
from dataclasses import asdict


def code():return sha(Path(__file__).read_bytes()+(synthesis()+adapter()).encode())


def companion(s,ctrl,words,state,logic,w,program,override,extra):
    a,b=words
    g=ctrl.g
    p,v,z=ctrl.column(state.cols,words)
    start=ctrl.signal(state.initial)
    carry,uses=decode_gates(g,start,p[:-1],v[:-1],w,program,override)
    ys=[g.XOR(x,y) for x,y in zip(z,carry,strict=True)]
    direct=[]
    arithmetic=[]
    end=[]
    for row,t,gate,k in zip(s.primary.rows,s.modes,extra,state.initial,strict=True):
        use=row.kind()
        direct.append(gate if use=='logic' else 0)
        arithmetic.append(gate if use=='state' else 0)
        q=t.rule if t.rule.origin==k else invert(t.rule)
        term=lut(g,q.end,(a[-1],b[-1],carry[-1])) if q.flag else 0
        end.append(g.AND(term,gate))
    active=ctrl.choose(direct)
    select=ctrl.choose(arithmetic)
    (logic_bits,)=ctrl.column((logic,),words)
    out=[g.OR(g.AND(active,d),g.AND(select,j)) for d,j in zip(logic_bits,ys,strict=True)]
    out[0]=g.OR(out[0],ctrl.choose(end))
    return out,ys,uses


def emit(s,block,x,w,program,override=None,check=True):
    require(len(program)==w.latent and all(type(v)==int and 0<=v<9 for v in program),'code')
    task=s.primary
    c=task.word.c
    g=Graph(s.g.n)
    g.out=[None]*len(s.g.out)
    pins=tuple(2*i for i in range(s.g.n+1))
    ctrl=Control(g,[pins[i] for i in c.ctrl])
    vals=tuple(tuple(pins[i] for i in k) for k in c.operands)
    memo={}
    extra=tuple(0 if row.move else realize(task.word.u,g,t.gate,pins,memo)
                for row,t in zip(task.rows,s.modes,strict=True))
    if s.companion:
        require(x is not None and len(vals)==2 and all(block.enable),'secondary outputs')
        ys,secondary,uses=companion(s,ctrl,vals,block,x,w,program,override,extra)
        for i,t in zip(s.companion.word.c.result,secondary,strict=True):g.out[i]=t
    else:
        ops=roles(ctrl,vals,task,s.modes)
        ys,_,uses=apply(block,ctrl,ops,w,program,override,extra)
    ys=output_adjust(task,ctrl,vals,ys)
    for j,h in zip(c.result,ys,strict=True):g.out[j]=h
    for group in ports(s.mod,'output'):
        if len(group)==1:g.out[group[0]]=alias(task,g,group[0])
    changed=[i for i,t in enumerate(g.out) if t is not None]
    old=[i for i,t in enumerate(g.out) if t is None]
    for j,t in zip(old,clone(s.g,g,[s.g.out[i] for i in old]),strict=True):g.out[j]=t
    g=g.prune()
    proof=verify(s.g,g,c,changed) if check else None
    return g,uses,proof


def programs(n,b,net,a):
    for name in a.networks:
        w=organize(base(n,name))
        for tag,model in (('size',None),('trained',net)):
            q,_=decode_fixed(w,b,model)
            yield name+'.'+tag,w,tuple(map(int,q)),{}
        yield name+'.constant',w,(0,)*w.latent,{}
    for deadline in a.deadlines:
        for tag,model in (('size',None),('trained',net)):
            w,q,info=generate(n,b,model,deadline,a.span)
            yield 'deadline'+str(deadline)+'.'+tag,w,tuple(map(int,q)),info


def writers(paths):
    tables={'tree':{}}
    meta={}
    for path in paths:
        p,q=read(path)
        name=q['config']['method']
        require(name not in meta,'duplicate writer')
        meta[name]=dict(config=q['config'],proposals=sha(raw([asdict(c) for v in p.values() for c in v[0]])))
        for how in ('better','equal','direct'):
            table={}
            for k,v in p.items():
                cell=choose(v,'size')
                if not cell:continue
                ref=synthesize(*k)
                if cell==ref:continue
                if how=='better' and (cell.size,cell.depth)>=(ref.size,ref.depth):continue
                if how=='equal' and cell.size>ref.size:continue
                table[k]=cell
            tables[name+'.'+how]=table
    return tables,meta


def restore_graph(src,data,tag,tables):
    require(data['engine']==code() and data['parent']==sha(src),'unrecognized program')
    entry=data['plans'][tag]
    s=recover(src,data['main'],data['other'])
    block,x=next((b,v) for k,b,v in plans(s,library(),data['take'],data['styles']) if k==data['block'])
    w=organize(Network(len(s.primary.word.c.result)-1,unpack(entry['network'])))
    g,used,proof=emit(s,block,x,w,tuple(entry['program']),tables[entry['writer']])
    sig=sha(g.binary())
    require(sig==entry['graph'] and raw(proof)==raw(data['proofs'][sig]) and
            raw(used)==raw(entry['uses']),'changed circuit')
    text=g.verilog(s.top,s.mod['ports'],recover=False).encode()
    return s.top,text,dict(engine=code(),tag=tag,graph=sig,score=g.score(),proof=proof,
                     source=sha(src),candidate=sha(text),model=data['model'],writer=entry['writer'])


def screen(a):
    torch.set_num_threads(1)
    t=cpu()
    model,_=restore(a.model)
    tables,meta=writers(a.writers)
    print('writers',[(k,len(v)) for k,v in tables.items()],cpu()-t,flush=True)
    a.out.mkdir(exist_ok=True,parents=True)
    seen=set()
    for name,src in sources(a):
        t=cpu()
        wall=time.monotonic()
        seen.add(name)
        s=recover(src,a.main,a.other)
        n=len(s.primary.word.c.result)-1
        b,x=next((b,x) for k,b,x in plans(s,library(),a.take,a.styles) if k==a.block)
        path=a.out/(name+'.json')
        rec=dict(main=a.main,other=a.other,take=a.take,styles=a.styles,block=a.block,
                 model=sha(a.model.read_bytes()),writers=meta,engine=code(),parent=sha(src),
                 span=a.span,deadlines=a.deadlines,networks=a.networks)
        if path.exists():
            old=json.loads(path.read_bytes())
            require(all(raw(v)==raw(old[k]) for k,v in rec.items()),'changed experiment')
            rec.update(metrics=old['metrics'],proofs=old['proofs'])
        else:rec.update(metrics={},proofs={})
        rec.update(plans={})
        pool={}
        for tag,w,plan,extra in programs(n,b,model,a):
            distinct=set(w.tokenization(plan))
            print('plan',tag,w.latent,dict(Counter(plan)),round(cpu()-t,3),flush=True)
            results={}
            for method,table in tables.items():
                action=tuple(sorted((k,table[k]) for k in distinct if k in table))
                if action in results:g,h,used=results[action]
                else:
                    g,used,_=emit(s,b,x,w,plan,table,False)
                    h=sha(g.binary())
                    results[action]=g,h,used
                if h not in rec['proofs']:
                    checked,_,proof=emit(s,b,x,w,plan,table)
                    require(h==sha(checked.binary()),'unstable')
                    rec['proofs'][h]=proof
                    print(tag,method,h[:9],g.score(),len(used),proof['nodes'],round(cpu()-t,3),flush=True)
                pool[h]=g
                rec['plans'][tag+'.'+method]=dict(network=w.network().parts,program=plan,writer=method,
                                  uses=used,stats=extra,score=g.score(),graph=h)
            write(path,rec)
        if a.measure:
            pending=[h for h in pool if h not in rec['metrics']]
            for j in range(0,len(pending),6):
                group={k:pool[k] for k in pending[j:j+6]}
                scores=outcome(group)
                for h,q in scores.items():print(h[:9],q.get('area'),q.get('slack'),q.get('error',''),flush=True)
                rec['metrics'].update(scores)
                write(path,rec)
        rec.update(cpu=cpu()-t,wall=time.monotonic()-wall,peak_kib=resource.getrusage(0).ru_maxrss)
        write(path,rec)
        print('total',name,len(pool),rec['cpu'],rec['peak_kib'],flush=True)
    require(seen==set(a.only),'subject')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','model','out'):p.add_argument(k,type=Path)
    p.add_argument('--writers',type=Path,nargs='*',default=[])
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--block',required=True)
    p.add_argument('--styles',nargs='+',default=['free','blank','steady'])
    p.add_argument('--networks',nargs='*',default=['bk'])
    p.add_argument('--deadlines',type=int,nargs='*',default=[24,32,44])
    p.add_argument('--measure',action='store_true')
    for k,v in dict(main=0,other=-1,take=2,span=9).items():p.add_argument('--'+k,type=int,default=v)
    screen(p.parse_args())
