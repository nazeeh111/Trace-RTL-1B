"""Isolated closed-function ranking engine for the processor packet adapter.

Run in a fresh interpreter. The processor constructor and the fitting
stack have legacy unqualified imports with incompatible module names.
The engine receives exact two-pin cells only. It never sees top-level
processor ports, candidate RTL, implementation reports or source files.
"""
from pathlib import Path
from collections import Counter
import io,json,resource,sys
from contextlib import redirect_stdout
import closed_tree as tree
import closed_template as templates
from closed_template import api
import closed_writer as editor
import closed_constructor as constructor
import closed_draw as draw
import closed_quotient as static
import closed_assignment as solve
import closed_rebind as edit
import closed_potential as mapper
from closed_tree import enc,raw,sha,check,cpu,solution
from closed_terminal import torch,before

MAX_COLUMNS=16384
MAX_STATES=512


def code():
    return sha(Path(__file__).read_bytes()+(editor.code()+draw.code()+templates.code()).encode())


def definition(name):
    if name.startswith('energy'):
        return (constructor,'energy_models',
                {'energy_shuffled':'shuffled','energy_blind':'blind'}.get(name,'energy'))
    if name.startswith('editor'):return editor.fit,'dwriters','late'
    return mapper,'quotient_models','decoded'


def read_model(path,name,seed,source):
    loader,group,mode=definition(name)
    net,head=loader.restore(path)
    cfg=head['config']
    initial=name in ('initial','editor_init','energy_init')
    check(head['format']==('fp32' if initial else 'int8') and head['epoch']==(0 if initial else 12)
          and cfg['mode']==mode and cfg['epochs']==12 and cfg['seed']==seed,'weight configuration')
    if group=='dwriters':check(cfg['corpus']==editor.CORPUS['d'],'editor corpus')
    elif group=='quotient_models':
        check(cfg['plan']==source and cfg['examples']==1024,'mapper corpus')
    else:
        check(cfg['source']['anchor']==source and cfg['source']['examples']==1024,'column corpus')
    return (mapper.bytes_model(net) if initial else net).eval()


def release(folder,out,seed=10861,energy=False):
    bank=templates.library(folder)
    records={}
    files={'library.json':raw(bank)+b'\n'}
    names=['mapper','initial','editor','editor_init']
    if energy:names+=['energy','energy_init','energy_blind','energy_shuffled']
    for name in names:
        loader,group,mode=definition(name)
        d=folder/group/(mode+'-'+str(seed))
        path=d/('initial.safetensors' if name in ('initial','editor_init','energy_init')
                else 'net.int8.safetensors')
        stamp=json.loads((d/'training.json').read_bytes())
        payload=path.read_bytes()
        check(sha(payload)==stamp['files'][path.name],'changed state')
        read_model(path,name,seed,bank['source'])
        key=name+'.safetensors'
        files[key]=payload
        records[name]=sha(payload)

    out.mkdir(parents=True,exist_ok=True)
    for key,b in files.items():
        path=out/key
        if path.exists():check(path.read_bytes()==b,'frozen release changed')
        else:path.write_bytes(b)
    return dict(core=code(),library=sha(files['library.json']),models=records,source=bank['source'])


def rollout(q):
    p=q.problem
    x,y=p.inputs,p.allowed
    gate=[q.program.gates,q.program.roots]
    source=[sha(raw([x,y])),0,x,y,[gate]]
    local,_,summary=enc.grow([source],tree.CONFIG)
    decoded,graphs,_=enc.fresh(local)
    row=tree.tree(decoded[0])
    check(len(row['cells'])<=13 and solution(row['cells'][0]['gate'])==q.program,'changed anchor')
    return row,graphs,dict(summary)


def proposal(w,words,path,label,tag):
    return dict(gate=[w.gates,w.roots],words=words,path=path,label=label,candidate=tag)


def rate(records,graphs,model):
    p=draw.ranker(model,graphs) if graphs else {}
    return [p[r['graph']][1] if r['graph'] is not None else 0 for r in records]


def tree_candidates(q,mode,models,count,guard):
    r,graphs,summary=rollout(q)
    entries=r['cells']
    output=[]
    for j,c in enumerate(entries):
        guard()
        path=[j]
        while entries[path[-1]]['parent']>=0:path.append(entries[path[-1]]['parent'])
        cell=solution(c['gate'])
        output.append(proposal(cell,q.words,tuple(reversed(path)),c.get('method','base'),c['full']))
    if mode in ('editor','editor_init'):
        if len(entries)>1:
            keys,x=editor.examples([r])
            scores=editor.predict(models[mode],x,keys)
            order=editor.policy(scores,[r],keys,0)[0]['chain']
        else:order=[]
    elif mode in ('baseline','global'):order=[]
    else:
        if mode in ('mapper','initial'):prices=rate(entries,graphs,models[mode])
        elif mode in ('cut','greedy'):prices=[z['flow'][0] for z in entries]
        elif mode=='size':
            prices=[graphs[z['graph']].score()[0] if z['graph'] else 0 for z in entries]
        elif mode=='flow':
            prices=[static.cover(*static.quotient(graphs[z['graph']]))[0] if z['graph'] else 0
                    for z in entries]
        else:raise ValueError('unrecognized tree policy')
        order=before(r,prices)['greedy' if mode=='greedy' else 'tickets']
    count.update(local_states=len(entries),local_graphs=len(graphs))
    return output,order


def cost_size(e,n):
    total=0
    for universe in solve.planes(n):
        a,b=solve.bounds(e.rows,universe)
        total+=1<<(a^b).bit_count()
    return total


def column_candidates(q,mode,models,count,guard):
    p=q.problem
    anchor=q.program
    eligible=[]
    for e in edit.edits(p,q.program):
        guard()
        if e.gate==-1 and e.variants()==1:continue
        size=cost_size(e,q.bits)
        if size>1024:continue
        eligible.append((e.program.charge(),size,e.token(),e))
    entries=[]
    proposals=[]
    graphs={}
    seen=set()
    def retain(cell,words,path,label):
        adjusted=edit.bind(p,words)
        g,tag,_=enc.close_graph(adjusted,cell,edit.reference(p))
        if tag in seen:return
        seen.add(tag)
        key=sha(g.binary()) if g is not None else None
        if g is not None:graphs[key]=g
        entries.append(dict(graph=key))
        proposals.append(proposal(cell,words,path,label,tag))
    retain(anchor,q.words,(0,),'base')
    policy=models.get(mode,mode)
    # Each seed receives the same bounded prefix under all column policies.
    remaining=MAX_COLUMNS//4
    for j,(_,size,token,e) in enumerate(sorted(eligible)[:12],1):
        guard()
        if size>remaining:continue
        remaining-=size
        frame=constructor.col.program(p,e)
        choices=solve.reachable(e.rows,q.bits)
        check(sum(map(len,choices))==size,'column accounting')
        matrix=constructor.Matrix([(0,frame,choices)])
        (table,_),=matrix.costs(policy)
        old=constructor.nearest(e.rows,q.words)
        count.update(columns=size,assignment_tasks=1)
        if policy=='nearest':words=old
        else:
            result=solve.solve(e.rows,table,old,MAX_STATES)
            count.update(states=result.states)
            if not result.exact:
                count.update(unresolved=1)
                continue
            words=result.words
        e.repair(p,words,strict=True)
        retain(e.program,words,(0,j),'control')
    prices=rate(entries,graphs,models['mapper'])
    order=sorted(range(1,len(entries)),key=lambda k:(prices[k],k))[:3]
    count.update(local_states=len(entries),local_graphs=len(graphs))
    return proposals,order



def perform(data):
    root=Path(data['store'])
    blob=(root/'manifest.json').read_bytes()
    check(sha(blob)==data['weights'],'weight manifest digest')
    info=json.loads(blob)
    check(info['core']==code() and data['mode'] in info['modes'],'wrong core')
    models={}
    for key in data['needed']:
        check(key in info['models'] and key.replace('_','').isalpha(),'bad model key')
        p=root/(key+'.safetensors')
        check(sha(p.read_bytes())==info['models'][key],'bad weight')
        models[key]=read_model(p,key,info['seed'],info['source'])
    def guard():
        if cpu()>100.:raise TimeoutError('local tree limit')
    count=Counter()
    rows=[]
    check(0<len(data['seeds'])<=4,'seed cap')
    for gate,n,words in data['seeds']:
        guard()
        q=api.request(solution(gate),n,words)
        decide=column_candidates if data['columns'] else tree_candidates
        proposals,order=decide(q,data['mode'],models,count,guard)
        rows.append([proposals,order])
    check(count['columns']<=MAX_COLUMNS,'column ceiling')
    return dict(rows=rows,count=count,cpu=cpu())


def main():
    # The soft limit also bounds a single long native join.
    current,hard=resource.getrlimit(resource.RLIMIT_CPU)
    bound=min([110,*[n for n in (current,hard) if n!=resource.RLIM_INFINITY]])
    resource.setrlimit(resource.RLIMIT_CPU,(bound,hard))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data=json.load(sys.stdin)
    with redirect_stdout(io.StringIO()):
        if data['command']=='release':
            result=release(Path(data['training']),Path(data['out']),data['seed'],data['energy'])
        else:
            check(data['command']=='score','unknown command')
            result=perform(data)
    sys.stdout.buffer.write(raw(result))


if __name__=='__main__':main()
