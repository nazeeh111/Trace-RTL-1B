"""Matched interventions on the frozen and cost-adapted decoder.

Force one signed gate and retirement mask. Each sibling gets the same
continuation engine and horizon. Commit only a checked *whole* solution
to the map queue. Missing solutions stay in the ledger and do not count
as proofs of infeasibility. Never use their notional area in a report.
"""
from premium import (Path,sys,STUDY,torch,sha,raw,check,json,np,Counter,defaultdict,
        sqlite3,resource,argparse,os,model,freeze,read,cpu,code as policy,restore,inspect,accelerated)
from proposals import (verify_word,graph,prices,task,solution,portable,frontier,create,
        commit,step,Problem,Solution,tools,code as trajectory)
from postmap import payload_hash
from live import moves,columns,after
from policybeam import lookup
sys.path.insert(0,str(STUDY/'grafts'))
from widebeam import generation,code as classical
from dataclasses import dataclass


def code():return sha(Path(__file__).read_bytes()+(classical()+policy()).encode())


@dataclass(frozen=True)
class Place:
    parent:int
    spec:object
    source:object
    ids:tuple
    gates:tuple
    ref:tuple


def states(j,row):
    """Use a concrete decoder rollout as the context, never as the label."""
    if not row['kept']:return
    p=task(row['profile'])[1]
    w=solution(row['kept'][0]['solution'])
    for t,problem,remaining,ready in frontier(p,w):
        if not 3<=len(problem.inputs)<=9 or t>=9:continue
        outputs={z>>1 for z in w.roots if z>=0}
        uses=outputs|{v for gate in w.gates[t:] for v in gate[:2]}
        ids=tuple(sorted(u for u in uses if u<len(p.inputs)+t))
        check(len(ids)==len(problem.inputs),'misaligned prefix')
        yield Place(j,problem,p,ids,w.gates[:t],tuple(ready))


def select(row,a):
    grouped=defaultdict(list)
    for j,item in enumerate(row['rows'][:a.take]):
        starts=list(states(j,item))
        if not starts:continue
        # Always include the earliest available choice. A second, deeper
        # point is picked by a hash rather than success of the rollout.
        opts=[starts[0]]
        if len(starts)>1:
            opts.append(min(starts[1:],key=lambda t:sha(raw([a.seed,t.source.inputs,t.spec.inputs]))))
        for pos in opts:grouped[len(pos.ids)].append(pos)
    return grouped


def proposals(pos,score,legal,top):
    p=pos.spec
    n=len(pos.ids)
    extra,entries=lookup(n)
    valid=legal&(extra<=10-len(pos.gates)+2-n)[None,:]
    order=np.flatnonzero(valid.reshape(-1))
    ids=order[np.argsort(-score.reshape(-1)[order],kind='stable')]
    taken=set(p.inputs)|{p.mask^x for x in p.inputs}|{0,p.mask}
    choices=[]
    for addr in ids:
        i,j,k=entries[addr//4]
        if step(i,j,k,p.inputs,p.mask) in taken:continue
        choices.append(int(addr))
        if len(choices)>=top:break
    return choices


def generate(block,actor,head,a,audit):
    tasks=[(pos.spec.inputs,pos.spec) for pos in block]
    with accelerated():
        x,s,m=inspect(actor,tasks,audit)
        shifts=head(x)
    for j,pos in enumerate(block):
        earlier=proposals(pos,s[j].numpy(),m[j].numpy(),a.top)
        later=proposals(pos,(s[j]+shifts[j]).numpy(),m[j].numpy(),a.top)
        options=sorted(set(earlier)|set(later))
        if len(options)<2:continue
        r=dict(parent=pos.parent,ids=pos.ids,prefix=pos.gates,ready=pos.ref,
             options=options,frozen=earlier,residual=later,full=sha(raw([pos.spec.inputs,pos.spec.allowed])),
             depth=len(pos.gates),base=s[j].flatten()[options].tolist(),out=[None]*len(options),
             x=x[j].flatten(0,1)[options].half().numpy().tobytes().hex())
        yield pos,r


def residual(pos,addr):
    p=pos.spec
    n=len(pos.ids)
    i,j,k=moves(n)[addr//4]
    keep=addr%4
    wires=columns(p.inputs,i,j,k,keep,p.mask)
    ids=tuple(pos.ids[r] for r in after(n,i,j,keep))+(len(pos.source.inputs)+len(pos.gates),)
    gates=pos.gates+((pos.ids[i],pos.ids[j],k),)
    check(len(wires)==len(ids) and 2<=len(wires)<=10 and len(gates)<10,'unsupported continuation')
    return Problem(wires,p.allowed,p.mask),ids,gates


def bind(source,ids,gates,z):
    ids=list(ids)
    path=list(gates)
    for u,v,k in z.gates:
        path.append((ids[u],ids[v],k))
        ids.append(len(source.inputs)+len(path)-1)
    ends=tuple((2*ids[i>>1]+(i&1)) if i>=0 else i for i in z.roots)
    out=Solution(tuple(path),ends)
    pruned=out.prune(len(source.inputs))
    check(pruned.verify(source) and len(path)<=10,'invalid reconstruction')
    return pruned,len(path)-len(pruned.gates)


def complete(rows,a):
    schedule=defaultdict(list)
    for pos,row in rows:
        for i,addr in enumerate(row['options']):
            problem,ids,gates=residual(pos,addr)
            schedule[len(ids),10-len(gates)].append((pos,row,i,problem,ids,gates))
    graphs={}
    counts=Counter()
    for (n,cap),jobs in sorted(schedule.items()):
        claims=[j[3] for j in jobs]
        for (pos,row,i,p,ids,gates),(z,c) in zip(jobs,generation(claims,cap,a.beam,a.mode),strict=True):
            counts.update(tries=1,expanded=c[0],evaluated=c[1])
            if z is None:continue
            w,pruned=bind(pos.source,ids,gates,z.verify(p))
            verify_word(pos.source,w,pos.source.inputs[:2])
            g=graph(len(pos.source.inputs),w,4)
            key=sha(g.binary()) if g else None
            if key:graphs[key]=g
            counts.update(solved=1,pruned=int(pruned>0))
            row['out'][i]=dict(solution=portable(w),dead=pruned,graph=key)
    return graphs,counts


def outcome(measures,record):
    if record is None:return
    if record['graph'] is None:return 0.,2.
    return measures[record['graph']][:2]


def one(r,actor,head,a):
    start=cpu()
    rows=[]
    for n,block in sorted(select(r,a).items()):
        rows.extend(generate(block,actor,head,a,r['i']==0))
    end=cpu()
    graphs,counts=complete(rows,a)
    t=cpu()
    prices4=prices(graphs,a.batch)
    counts.update(screen_s=end-start,search_s=t-end,map_s=cpu()-t,mapped=len(graphs))
    for pos,item in rows:
        paid=[outcome(prices4,x) for x in item['out']]
        check(all(v is None or v[1]>=0 for v in paid),'local slack')
        base=paid[item['options'].index(item['frozen'][0])]
        new=paid[item['options'].index(item['residual'][0])]
        counts.update(states=1,roots=int(not item['depth']),
              disagreed=int(item['frozen'][0]!=item['residual'][0]),prior=int(bool(base)),
              new=int(bool(new)),both=int(bool(base and new)),mixed=int(any(paid) and not all(paid)),
              distinct=int(len({v[0] for v in paid if v})>1))
        if base and new:counts.update(saved=base[0]-new[0],prior_area=base[0],new_area=new[0])
    parents={str(item['parent']):r['rows'][item['parent']]['profile'][:2] for _,item in rows}
    return dict(i=r['i'],parents=parents,rows=[item for _,item in rows],counts=dict(counts),
                prices=prices4,key=payload_hash(r),cpu=cpu()-start)


def run(a):
    freeze()
    start=cpu()
    db=sqlite3.connect(a.source.resolve().as_uri()+'?mode=ro',uri=True)
    old=json.loads(db.execute('select stamp from settings where i=0').fetchone()[0])
    actor=model(a.parts)
    head,meta=restore(a.head)
    cfg=json.loads((a.head.parent/'job.json').read_bytes())
    check(old['version']==trajectory() and raw(actor.model.metadata)==raw(old['model']) and
          meta['job']==sha(raw(cfg)) and cfg['config']['end']<=1024 and a.stop<=1024,
          'wrong intervention context')
    setup=dict(code=code(),trajectory=sha(raw(old)),head=sha(a.head.read_bytes()),tools=tools(),
          settings={k:v for k,v in vars(a).items() if not isinstance(v,Path) and
                    k not in ('start','stop','step')})
    dst=create(a.out,setup)
    counts=Counter()
    print('job',sha(raw(setup)),round(cpu()-start,4),flush=True)
    with torch.inference_mode():
        for i in range(a.start,a.stop,a.step):
            r=read(db,i)
            item=read(dst,i)
            if item is None:
                item=one(r,actor,head,a)
                commit(dst,i,item)
            check(i==item['i'] and item['key']==payload_hash(r),'inconsistent sample')
            counts.update(item['counts'])
            print(i,{k:round(v,4) for k,v in counts.items()},round(cpu()-start,4),
                  resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','parts','head','out'):p.add_argument(name,type=Path)
    for name,v in dict(start=0,stop=1024,step=8,take=48,seed=7919,top=4,beam=24,mode=0,batch=48).items():
        p.add_argument('--'+name,type=int,default=v)
    run(p.parse_args())
