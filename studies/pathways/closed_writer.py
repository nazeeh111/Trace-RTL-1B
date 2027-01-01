"""First move, continuation and three-ticket policies on exactly the same actions.

This executable only reads unpriced plans and learned parameters. Three
tickets mean the first edit, then the two children of the chosen edit.
The separate breadth view uses up to three first edits without children.
"""
import closed_tree as tree
from closed_tree import (plan,edges,Path,Counter,task,solution,check,raw,sha,dump,cpu,
                         resource,argparse,freeze,json)
import editor_fit as fit
from program_state import describe,action
from two_holes import splice
from gate_writer import action_score,torch,np,GateWriter
import nominate


SEEDS=(10861,17239,34511)
MODES=('late','now','permute')
CORPUS={'l':'3f3d1f26ddad2188225847d50f28e87ab0db3b4b0d1558f996b92e6fe2fd044d',
        'd':'109459db067feae034cb15839d0e8b3ab6a4dcfd4e054e4ca9cb76c5b6c09576'}


def code():
    return sha(Path(__file__).read_bytes()+(tree.code()+fit.code()+nominate.code()).encode())


def load(folder,domain,mode,seed):
    path=folder/(domain+'writers')/(mode+'-'+str(seed))
    selected=path/'net.int8.safetensors'
    model,meta=fit.restore(selected)
    evidence=json.loads((path/'training.json').read_bytes())
    h=sha(selected.read_bytes())
    expected=dict(seed=seed,mode=mode,corpus=CORPUS[domain],examples=4963,lr=.002,batch=96,
                  epochs=12,smoke=False,torch=meta['config']['torch'])
    check(expected==meta['config']==evidence['config'] and meta['epoch']==12 and
          meta['format']=='int8' and evidence['files'][selected.name]==h,'different editor')
    return model,h


def examples(rows):
    keys=[]
    groups=[]
    for k,r in enumerate(rows):
        p=task((r['x'],r['y']))[1]
        vertices=r['cells']
        for i,nodes in enumerate(edges(r)):
            if not nodes:continue
            check(len(nodes)<=4,'branching factor')
            w=solution(vertices[i]['gate'])
            info=describe(p,w)
            lookup={(h.i,h.j):t for t,h in enumerate(info.rows)}
            slots=np.full(4,-1,np.int64)
            choices=np.full((4,3,4),-1,np.int64)
            for j,z in enumerate(nodes):
                q=vertices[z]
                at=lookup[tuple(q['at'])]
                a=tuple(q['move'])
                check(splice(p,w,info.rows[at],a)==solution(q['gate']),'inexact edit')
                slots[j]=at
                choices[j]=action(a)
            keys.append([k,i,nodes])
            groups.append(dict(**info.data(),labels=slots,steps=choices))
    x={k:torch.from_numpy(np.stack([e[k] for e in groups])) for k in fit.INPUTS}
    return keys,x


@torch.inference_mode()
def predict(net,x,keys,batch=96):
    scores=[]
    for idx in torch.arange(len(keys)).split(batch):
        features=fit.prepare(x,idx)
        v=net(*features)
        rank=action_score(v,*features[-2:])
        scores.append(torch.stack([rank,v[-1],rank-v[-1]],-1))
    result=torch.cat(scores)
    check(torch.isfinite(result).all(),'invalid price')
    return result.numpy()


def policy(results,rows,keys,column):
    remaining=[dict() for _ in rows]
    for idx,(k,at,nodes) in enumerate(keys):
        order=sorted(range(len(nodes)),key=lambda i:-float(results[idx,i,column]))
        remaining[k][at]=[nodes[j] for j in order]
    return [schedule(r,t) for r,t in zip(rows,remaining,strict=True)]


def distinct(r,proposal,cap=3):
    cells=r['cells']
    seen={cells[0]['full']}
    chosen=[]
    for i in proposal:
        tag=cells[i]['full']
        if tag not in seen:
            seen.add(tag)
            chosen.append(i)
        if len(chosen)==cap:break
    return chosen


def schedule(r,orders):
    # Discard duplicate whole graphs. Never replace a missing child with
    # a visit to another branch. Single and three-step charges are separate.
    first=orders.get(0,[])
    if not first:return dict(chain=[],breadth=[])
    root=first[0]
    nexts=orders.get(root,[])
    return dict(chain=distinct(r,[root,*nexts]),breadth=distinct(r,first),
                pivot=root,root_order=first)


def rule(rows,cost,kind):
    out=[]
    for r,z in zip(rows,cost,strict=True):
        states=r['cells']
        choices={}
        for i,children in enumerate(edges(r)):
            order=sorted(children,key=lambda j:(z[j],j))
            if kind=='greedy':order=[j for j in order if z[j]<z[i]]
            choices[i]=order
        out.append(schedule(r,choices))
    return out


def classical(rows,forest=None):
    cases=[]
    features=[]
    for r in rows:
        n=len(r['x'])
        parts=r['cells']
        for cell in parts:
            p=task((r['x'],r['y']))[1]
            z=solution(cell['gate'])
            v=tree.enc.lift_word.generate(p,z,4)[0]
            cases.append((n,z))
            features.append([cell['flow'][0],*v.score(),z.charge(),len(z.gates)])
    m=[len(r['cells']) for r in rows]
    flat=np.asarray(features)
    cuts=np.cumsum(m)[:-1]
    for j,tag in enumerate(('cut','size','depth','charge','gates')):
        costs=np.split(flat[:,j],cuts)
        yield tag,rule(rows,costs,tag)
        yield tag+'_greedy',rule(rows,costs,'greedy')
    for v in ('phase','weighted','geometry','shuffle','network'):
        if v=='network' and forest is None:continue
        prices=nominate.score(cases,v,forest,4)
        costs=np.split(prices,cuts)
        yield 'est_'+v,rule(rows,costs,v)
        if v!='shuffle':yield 'est_'+v+'_greedy',rule(rows,costs,'greedy')
    for seed in SEEDS:
        costs=np.split(np.random.default_rng(seed).random(len(cases)),cuts)
        yield 'random-'+str(seed),rule(rows,costs,'random')


def run(a):
    freeze()
    torch.set_num_interop_threads(1)
    t0=cpu()
    rows,h=plan(a.input,'dev')
    t=cpu()
    out={}
    checks={}
    costs={}
    if a.classical:
        forest=None
        if a.forest:
            f=sorted(a.forest.glob('joint-*.int8.safetensors'))
            check(len(f)==3,'forest controls')
            forest=nominate.definition(f)
            checks['est_network']=[sha(u.read_bytes()) for u in f]
        out.update(classical(rows,forest))
        costs['static_all']=cpu()-t
    if a.domains:
        t=cpu()
        keys,x=examples(rows)
        costs['input']=cpu()-t
        for seed in a.seeds:
            for d in a.domains:
                for mode in a.modes:
                    t=cpu()
                    if d=='blank':
                        torch.manual_seed(seed)
                        net=fit.bytes_model(GateWriter(48,2,'late')).eval()
                        tag='random-initial-'+str(seed)
                    else:
                        net,tag=load(a.writers,d,mode,seed)
                    name=d+'_'+mode+'-'+str(seed)
                    check(name not in out,'duplicate policy')
                    start=cpu()
                    result=predict(net,x,keys)
                    finish=cpu()
                    for j,style in enumerate(('','_value','_actor')):
                        out[d+'_'+mode+style+'-'+str(seed)]=policy(result,rows,keys,j)
                    checks[name]=tag
                    costs[name]=dict(setup=start-t,forward=finish-start,order=cpu()-finish)
                    print('writer',name,tag,round(finish-start,5),flush=True)
                    if d=='blank':break
    check(out and all(len(v)==len(rows) for v in out.values()),'policy coverage')
    stamp=dump(a.output,dict(plan=h,engine=code(),weights=checks,policies=out))
    print('policies',stamp,len(out),len(rows),round(cpu()-t0,5),resource.getrusage(0).ru_maxrss,flush=True)
    print('costs',json.dumps(costs,sort_keys=True),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('input','writers','output'):ap.add_argument(k,type=Path)
    ap.add_argument('--forest',type=Path)
    ap.add_argument('--classical',action='store_true')
    ap.add_argument('--modes',choices=MODES,nargs='+',default=MODES)
    ap.add_argument('--domains',nargs='*',choices=('l','d','blank'),default=['l','d','blank'])
    ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    run(ap.parse_args())
