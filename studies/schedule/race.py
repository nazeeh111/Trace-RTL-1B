"""Anytime two-output synthesis with paired search and CPU budget controls.

The dynamic search cap never overrides semantic validation, either
here or in a containing RTL design. This is a proxy study on development
windows. A saved unit represents nominal cell charge, without timing.
"""
from precedence import (ROOT,Path,hashlib,json,gzip,defaultdict,Counter,np,time,
        check,sha,fast_policy,code as solver,project,schedule,confirm,argparse)
from paired import panel,DATA,raw,patch
from package import sha as file_sha
import beam_trial
import resource
import torch


def code():
    return sha(Path(__file__).read_bytes()+(solver()+fast_policy.code()).encode())


def read(file):
    data=file.read_bytes()
    return json.loads(gzip.decompress(data) if file.suffix=='.gz' else data)


def save(file,obj):
    data=raw(obj)
    tmp=file.with_suffix('.part')
    tmp.write_bytes(gzip.compress(data,compresslevel=4,mtime=0) if file.suffix=='.gz' else data+b'\n')
    tmp.replace(file)


def data():
    rows=panel()
    with patch.object(beam_trial,'batches',lambda *args:iter(rows)):
        cases,h=beam_trial.data(None,len(rows))
    check(h==DATA,'modified development panel')
    return cases


def model(spec):
    if spec in ('order','random','cell','fan','reverse'):
        return None,dict(policy=spec)
    return fast_policy.build(spec)


def score(agent,spec,cases,n):
    width=10*n*(n-1)
    if spec=='order':return None
    if spec=='random':
        # Key seeded random priorities. The program remains deterministic
        # when shuffled across different batch boundaries.
        return np.stack([np.random.default_rng(int(key[:12],16)).random(width,dtype=np.float32)
                         for key,*_ in cases])
    if spec in ('cell','fan','reverse'):
        ids=np.arange(width)
        keep=np.array([0.,1,1,2])[ids%4]
        op=ids//4%5
        cost=(op==4)*4.+((op==1)|(op==2))*1.
        q=dict(cell=-cost-.4*keep,fan=-keep-.03*cost,reverse=keep-.03*cost)[spec]
        return np.broadcast_to(q,(len(cases),width)).astype(np.float32)
    z,k,legal=agent.score([(p.inputs,p) for _,_,p,*_ in cases])
    joint=z[:,:,None]+(k if k is not None else np.array([0.,-5.,-5.,-10.],np.float32))
    return np.where(legal,joint,-1.e4).reshape(len(cases),width).astype(np.float32)


def blocks(cases,batch):
    by=defaultdict(list)
    for i,(_,_,p,*_) in enumerate(cases):
        by[len(p.inputs)].append(i)
    work=[]
    for n,idx in sorted(by.items()):
        check(2<=n<=8,'unsupported panel width')
        for i in range(0,len(idx),batch):work.append((n,idx[i:i+batch]))
    # Interleave arities to avoid reserving only short problems for
    # an early exit. Every record receives the same requested budget.
    return sorted(work,key=lambda v:v[1][0])


def budget(tag):
    check(len(tag)>1 and tag[0] in 'tc' and tag[1:].isdigit() and int(tag[1:])>0,'budget')
    count=int(tag[1:])
    return dict(transitions=count,nanos=0) if tag[0]=='t' else dict(transitions=10**10,nanos=1000*count)


def selection(cases,pre,agent,spec,plan,budget):
    n=len(cases[0][2].inputs)
    terms=len(cases)
    initial=time.process_time_ns()
    scores=score(agent,spec,cases,n)
    pause=time.process_time_ns()
    policy=pause-initial
    allowance=budget['nanos']*terms
    left=0
    if allowance:
        # Retain a small dispatch margin. A batch going over budget
        # forfeits ALL of its returns for that arm, including valid ones.
        left=(allowance-policy)//terms-5000
    empty=bool(allowance and left<1000)
    if empty:
        status=np.full((terms,29),-1,np.int32)
        counters=np.zeros((terms,12),np.uint64)
    else:
        status,counters=schedule(pre,n,scores,cap=budget['transitions'],nanos=left,**plan)
    end=time.process_time_ns()
    failed=bool(allowance and end-initial>allowance)
    if failed:status[:]=-1
    used=end-initial
    mark=time.process_time_ns()
    confirm([v[2] for v in cases],status)
    validation=time.process_time_ns()-mark
    record=[]
    for (key,parent,p,inc,cost),row,stat in zip(cases,status,counters,strict=True):
        record.append([key,row.tolist(),stat.tolist()])
    return dict(scores=None if scores is None else sha(scores.astype('<f4').tobytes()),
                cpu_ns=used,actor_ns=policy,solver_ns=end-pause,
                proof_ns=validation,allowance_ns=allowance,empty=empty,over=failed,rows=record)


def analyze(cases,log,verify):
    lookup={k:(seed,p,w,cost) for k,seed,p,w,cost in cases}
    counts=Counter()
    paired={}
    for rec in log:
        counts.update(policy=rec['actor_ns'],solver=rec['solver_ns'],cpu=rec['cpu_ns'],
                      proof=rec['proof_ns'],limit=rec['allowance_ns'],skipped=int(rec['empty']),
                      over=int(rec['over']),blocks=1)
        check(rec['actor_ns']+rec['solver_ns']==rec['cpu_ns'] and
              rec['over']==bool(rec['allowance_ns'] and rec['cpu_ns']>rec['allowance_ns']),'clock')
        if verify:
            confirm([lookup[k][1] for k,s,t in rec['rows']],np.asarray([s for k,s,t in rec['rows']]))
        for k,s,t in rec['rows']:
            parent,p,w,base=lookup.pop(k)
            d,q=s[:2]
            hit=d>=0
            paid=q if hit else base
            saved=max(base-paid,0)
            first=s[27] if hit else base
            counts.update(tasks=1,solved=int(hit),original=base,charge=paid,saved=saved,
                          initial_saved=max(0,base-first),better=int(paid<base),worse=int(paid>base),
                          after_first=int(paid<first),expanded=t[0],compatible=t[1],bounds=t[4],
                          skipped_commuting=t[5],stopped=t[10],timer=t[11],alternatives=t[3],
                          final_wider=int(hit and s[25]>=0 and s[25]%4==3))
            paired[k]=(parent,base,int(hit),saved,base-paid,max(0,base-first),t[0])
    check(not lookup,'panel coverage')
    return dict(counts),paired


def run(a):
    begin=time.process_time()
    clock=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    full=data()
    check(0<a.count<=len(full) and 16<=a.batch<=512,'workload')
    cases=full[:a.count]
    plan=dict(limit=a.limit,canonical=a.canonical,sweeps=not a.dfs,monotone=a.monotone)
    list_specs={}
    for k in a.agents:
        name,spec=k.split('=',1)
        check(name.isalnum() and name not in list_specs,'agent')
        list_specs[name]=spec
    chunks=[]
    tick=time.process_time_ns()
    for n,indices in blocks(cases,a.batch):
        rows=[cases[i] for i in indices]
        chunks.append((rows,project([item[2] for item in rows])))
    transform=time.process_time_ns()-tick
    # Pay first-use creation of the common projection table separately.
    first,obs=chunks[0]
    tick=time.process_time_ns()
    schedule(obs,len(first[0][2].inputs),cap=1)
    init=time.process_time_ns()-tick
    print('ready',len(cases),len(chunks),round(transform/1.e6,3),round(init/1.e6,3),
          round(time.process_time()-begin,3),flush=True)
    a.out.mkdir(exist_ok=True,parents=True)
    for label,spec in list_specs.items():
        tick=time.process_time_ns()
        agent,identity=model(spec)
        setup=time.process_time_ns()-tick
        for tag in a.budgets:
            cfg=dict(method=code(),model=identity,label=label,budget=budget(tag),
                     data=DATA,count=len(cases),batch=a.batch,plan=plan)
            mark=sha(raw(cfg))
            target=a.out/(label+'-'+tag)
            target.mkdir(exist_ok=True)
            if not (target/'config.json').exists():save(target/'config.json',cfg)
            check(read(target/'config.json')==cfg,'changed run')
            records=[]
            real=time.monotonic()
            for j,(rows,truth) in enumerate(chunks):
                file=target/('%04d.json.gz'%j)
                if not file.exists():
                    t=time.monotonic()
                    rec=selection(rows,truth,agent,spec,plan,cfg['budget'])
                    save(file,dict(token=mark,block=j,record=rec,wall=time.monotonic()-t))
                rec=read(file)
                check(rec['token']==mark and rec['block']==j and
                      [e[0] for e in rec['record']['rows']]==[q[0] for q in rows],'changed block')
                records.append(rec['record'])
                if j%24==0:print(label,tag,j,round(sum(r['cpu_ns'] for r in records)/1.e9,4),flush=True)
            counts,rows=analyze(cases,records,False)
            summary=dict(config=cfg,common=dict(setup_ns=setup,projection_ns=transform,init_ns=init),
                          counts=counts,proof=sha(raw(records)),invocation_wall=time.monotonic()-real)
            result=target/'summary.json'
            if not result.exists():save(result,summary)
            old=read(result)
            check(all(old[k]==summary[k] for k in ('config','counts','proof')),'changed result')
            print('result',label,tag,counts['solved'],counts['saved'],counts['original']-counts['charge'],
                  round(counts['saved']/counts['original']*100,5),
                  counts['initial_saved'],round(counts['cpu']*1.e-9,4),
                  counts['expanded'],counts['over'],counts['skipped'],flush=True)
    print('ended',time.process_time()-begin,time.monotonic()-clock,
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('agents',nargs='+')
    p.add_argument('--budgets',nargs='+',default=['t512','t4096','t32768'])
    p.add_argument('--dfs',action='store_true')
    p.add_argument('--monotone',action='store_true')
    for key,v in dict(canonical=2,count=3072,batch=96,limit=7).items():
        p.add_argument('--'+key,type=int,default=v)
    run(p.parse_args())
