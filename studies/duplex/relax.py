"""Hindsight construction with per-instruction failure sets.

A failed attempt at one word can still make a different word cheaper.
Every submitted program must preserve *all* instructions of that word.
The discovery phase is separate and uses synthetic specifications only.
"""
from lattice import (Path,np,sha,raw,json,require,unpack,pack,Program,truth,Spectrum,torch,cpu,
        resource,Counter,argparse,challenge,time,END,decode,stream,condition,FEES,io,zlib,sqlite3,
        Corpus,fee,key_for,db_open,fetch,novelty,defaultdict,gzip,Rule,suite,code as engine,
        write,network,outcome_set,tasks,C,ptr,HERE,SIZE,array,PIN_LIMIT,lru_cache,dataclass,
        Index,improvement,transform,need,envelope)
from weaver import (Machine,Writer,evidence,unique_context,STEPS,START,NT,
                    restrict,specify,sample_inputs)
from descend import bits


def code():return sha(Path(__file__).read_bytes()+engine().encode())


def prompts(corpus,index,seed,count):
    # Request only operation profiles present on the fitting side.
    with np.load(corpus,allow_pickle=False) as d:
        fit=d['family'][:,0]>=26
        rows=tasks(d['z'][fit])
    fixed=need(index.rules)
    levels=np.unique(rows[rows&fixed==fixed])
    prices=index.labels()
    require(len(levels)>=count,'too many goals')
    rng=np.random.default_rng(seed)
    order=rng.permutation(levels)[:count]
    return order.astype(np.uint32),prices[order].astype(np.int32)


@torch.inference_mode()
def generate(model,info,rules,goals,limits,a,rng):
    modes=info['modes']
    require(tuple(map(tuple,modes))==rules.modes and 0<len(modes)<=32 and
            len(goals)==len(limits) and len(goals)>0,'profile')
    t=time.process_time()
    demand=np.repeat(goals,a.draws).astype(np.uint32)
    mandatory=need(rules)
    require((demand&mandatory==mandatory).all(),'mandatory support')
    exact=demand.copy()
    n=len(demand)
    intent=np.array([specify(k,modes) for k in goals])
    desired=np.repeat(intent,a.draws,axis=0)
    charges=np.repeat(limits//1024,a.draws)
    probes=rng.choice([-2,-1,0,1,2,3],size=n,p=[.1,.2,.3,.2,.12,.08])
    probes[::a.draws]=0
    # A single strict cap for all methods is optional. Otherwise spend
    # the same mix of tighter, equal and larger budgets for each task.
    cap=np.clip(charges+probes,29,46) if not a.cap else np.full(n,a.cap)
    pins=np.clip((cap-26)//3+rng.integers(-1,3,size=n),3,8)
    pins[::a.draws]=5
    through=rng.choice([2,3],size=n,p=[.9,.1])
    through[::a.draws]=2
    requested=desired if a.intent=='normal' else np.zeros_like(desired) if a.intent=='blind' else (
              np.roll(desired,len(modes)//2,axis=1))
    cond=condition(*[torch.from_numpy(q) for q in (requested,cap,pins,through)])
    if info.get('config',{}).get('mode')=='price':cond[:,:-3]=0
    ids=np.arange(n)
    prev=torch.full((n,1),START,dtype=torch.long)
    hidden=None
    out=np.full((n,STEPS),END,np.uint8)
    done=np.zeros(n,bool)
    stats=Counter()
    fees=np.zeros(NT,int);fees[8:14]=np.repeat(FEES,2)
    for j in range(STEPS+1):
        before=time.process_time()
        state,hits,num=unique_context(modes,np.ascontiguousarray(out[ids,:j]))
        stats.update(proof=time.process_time()-before,nodes=num)
        complete=state[:,0]==2
        done[ids[complete]]=True
        if complete.any():
            found=hits[complete,END]
            required=demand[ids[complete]]
            require(np.all(found&required==required),'lost capability')
        filter1=np.flatnonzero(~complete)
        if not len(filter1):break
        require(j<STEPS,'oversize')
        z=torch.from_numpy(filter1)
        prev=prev.index_select(0,z)
        if hidden is not None:hidden=tuple(c.index_select(1,z) for c in hidden)
        ids=ids[filter1]
        state=state[filter1]
        hits=hits[filter1].astype(np.uint32)
        features=cond.index_select(0,torch.from_numpy(ids))
        before=time.process_time()
        data=torch.from_numpy(state[:,None])
        if isinstance(model,Writer):
            fact=evidence(hits[:,None],demand[ids])
            p,_,hidden=model(prev,data,features,torch.from_numpy(fact),hidden)
        else:p,_,hidden=model(prev,data,features,hidden)
        stats['policy']+=time.process_time()-before
        scores=p[:,0].numpy()/a.temp
        require(np.isfinite(scores).all(),'nonfinite proposal')
        restrict(scores,state.astype(int),46)
        scores[(cap[ids]-state[:,6])[:,None]<fees]=-np.inf
        want=demand[ids,None]
        scores[hits&mandatory!=mandatory]=-np.inf
        dropped=np.bitwise_count(want&~hits)
        strict=dropped==0
        if a.style=='strict':scores[~strict]=-np.inf
        elif a.style=='salvage':
            possible=(np.isfinite(scores)&strict).any(1)
            scores[possible[:,None]&~strict]=-np.inf
            scores-=a.penalty*dropped
        elif a.style=='free':scores-=a.penalty*dropped
        else:raise ValueError('strategy')
        noise=rng.gumbel(size=(n,NT))
        noise[::a.draws]=0.
        take=np.flatnonzero(np.isfinite(scores).any(1))
        stats['blocked']+=len(ids)-len(take)
        if not len(take):break
        active=torch.from_numpy(take)
        hidden=tuple(c.index_select(1,active) for c in hidden)
        ids=ids[take]
        move=(scores[take]+noise[ids]).argmax(1)
        out[ids,j]=move
        prev=torch.from_numpy(move[:,None])
        stats['steps']+=len(ids)
        loss=dropped[take,move]
        if loss.any():
            remaining=hits[take,move]&demand[ids]
            cuts=ids[loss>0]
            demand[ids]=remaining
            stats['weaken']+=len(cuts)
            stats['clauses']+=int(loss.sum())
            if a.retarget and a.intent=='normal' and info.get('config',{}).get('mode','full')=='full':
                cond[cuts,:-3]=torch.from_numpy(
                      ((demand[cuts,None]>>np.arange(len(modes),dtype=np.uint32))&1).astype(np.float32))
    t1=time.process_time()
    order=np.flatnonzero(done)
    stats.update(draws=n,done=len(order),cpu_decode=t1-t)
    require(stats['blocked']+len(order)==n,'accounting')
    distinct={}
    records=[]
    for i in order:
        program=bytes(out[i,out[i]!=END])
        if program not in distinct:distinct[program]=pack(decode(program))
        key=distinct[program]
        records.append((int(i),key))
    if not records:
        stats['cpu']=time.process_time()-t
        return [],dict(stats)
    bank=list(dict.fromkeys(distinct.values()))
    budget=rules.evaluate(bank)
    ability={k:(int(v),int(p)) for k,v,p in zip(bank,budget.masks[:,0],budget.meta[:,0],strict=True)}
    stats.update(unique=len(bank))
    for i,p in records:
        m,f=ability[p]
        require(m&int(demand[i])==int(demand[i]) and f<=cap[i],'unverified hindsight')
        stats['hit' if m&int(exact[i])==int(exact[i]) else 'redirected']+=1
    stats['cpu']=time.process_time()-t
    return bank,dict(stats)


def start_points(index,targets,rng,mix):
    # Uniform and exploratory restarts from the current collection.
    labels=np.array(sorted(index.books),np.uint32)
    prices=index.cost[labels]
    records=[]
    for t in targets:
        valid=np.flatnonzero(labels&t==t)
        order=valid[np.argsort(prices[valid],kind='stable')]
        j=0 if not mix or rng.integers(3)==0 else int(rng.integers(min(mix,len(order))))
        records.append(transform(*index.books[int(labels[order[j]])]))
    return records


def neighborhood(rules,starts,a,rng):
    t=time.process_time()
    stats=Counter()
    keep={}
    mandatory=need(rules)
    for key in starts:
        x=rules.expand(key,31,16384)
        valid=(x.masks[:,0]&mandatory==mandatory)
        stats.update(source=1,attempted=len(x),valid=int(valid.sum()))
        if not valid.any():continue
        positions=np.flatnonzero(valid)
        price=fee(x.meta)
        # Dominance within this batch. For the same instruction set
        # cheaper gates cannot be displaced by later, dearer gates.
        profile=x.masks[positions,0]
        order=np.lexsort((price[positions],profile))
        values=profile[order]
        take=positions[order[np.r_[True,values[1:]!=values[:-1]]]]
        for k in take:
            charge=int(price[k])
            m=int(x.masks[k,0])
            if m not in keep or charge<keep[m][0]:keep[m]=charge,key_for(x.acts[k])
    stats.update(unique=len(keep),cpu=time.process_time()-t)
    return [v for f,v in keep.values()],dict(stats)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t0=time.process_time()
    start,args=Index.restore(a.index)
    require(sha(a.corpus.read_bytes())==args['source'] and a.goals>0 and a.batch>0 and
          a.draws>0 and 0<=a.cap<=46 and a.temp>0 and a.mix>=0,'parameters')
    table=start.fork()
    before=start.labels()
    all_=start.universe()
    calls,limits=prompts(a.corpus,start,a.seed,a.goals)
    model=info=None
    if a.style!='local':
        model,info=network(a.net)
        require(args['source']==info['corpus'],'model provenance')
    cfg=dict(source=code(),weights=sha(a.net.read_bytes()) if model else None,base=sha(a.index.read_bytes()),
             requests=sha(calls.tobytes()+limits.tobytes()),
             controls={k:getattr(a,k) for k in
                 ('goals','batch','seed','draws','cap','temp','mix','intent','style','penalty','retarget')})
    a.out.mkdir(exist_ok=True,parents=True)
    db=sqlite3.connect(a.out/'steps.sqlite')
    db.executescript('create table if not exists run(id integer primary key,cfg blob);'
           'create table if not exists steps(i integer primary key,record blob);')
    with db:db.execute('insert or ignore into run values(1,?)',(raw(cfg),))
    require(db.execute('select cfg from run').fetchone()[0]==raw(cfg),'cannot resume')
    costs=Counter()
    print('run',sha(raw(cfg)),cfg,'startup',round(time.process_time()-t0,3),flush=True)
    history=[]
    for j in range(0,len(calls),a.batch):
        if a.bound and costs['cost']>=a.bound:break
        past=db.execute('select record from steps where i=?',(j,)).fetchone()
        if past:
            row=json.loads(zlib.decompress(past[0]))
            keys=[bytes.fromhex(k) for k in row['keys']]
            if keys:table.add(table.rules.evaluate(keys))
        else:
            before_step=time.process_time()
            part=calls[j:j+a.batch]
            rng=np.random.default_rng(a.seed+j*7027)
            if model:
                keys,metrics=generate(model,info,table.rules,part,limits[j:j+a.batch],a,rng)
            else:
                initial=start_points(table,part,rng,a.mix)
                keys,metrics=neighborhood(table.rules,initial,a,rng)
            new=0
            if keys:new=table.add(table.rules.evaluate(keys))
            row=dict(begin=j,goals=len(part),keys=[k.hex() for k in keys],metrics=metrics,
                    new=new,cpu=time.process_time()-before_step)
            with db:db.execute('insert into steps values(?,?)',(j,zlib.compress(raw(row),1)))
        costs.update(row['metrics'])
        costs.update(n=row['goals'],replaced=row['new'],cost=row['cpu'])
        history.append(dict(i=j,elapsed=costs['cost'],changes=row['new']))
        if j==0 or (j//a.batch+1)%8==0:
            current=table.labels()
            report=improvement(before,current,all_)
            print('at',costs['n'],len(table.books),round(costs['cost'],3),
                  int(costs['attempted']+costs['draws']),report,resource.getrusage(0).ru_maxrss,flush=True)
            history[-1].update(report=report,hash=sha(current.tobytes()))
        if a.pause and j>=a.pause:return
    earnings=table.labels()
    total=improvement(before,earnings,all_)
    selected=calls[:costs['n']]
    actual=improvement(before,earnings,selected)
    other=improvement(before,earnings,np.setdiff1d(all_,selected))
    champion=table.audit()
    detail=dict(config=cfg,count=champion,totals=total,requested=actual,other=other,labels=sha(earnings.tobytes()))
    h=table.snapshot(a.out/'programs.json.gz',detail)
    capture=dict(record=detail,history=history,archive=h,counters=dict(costs),
            peak_kib=resource.getrusage(0).ru_maxrss,current_cpu=time.process_time()-t0)
    (a.out/'metrics.json').write_bytes(raw(capture)+b'\n')
    print('scores',total,actual,other,flush=True)
    print('end',h,dict(costs),round(capture['current_cpu'],4),capture['peak_kib'],flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('corpus','index','out'):p.add_argument(k,type=Path)
    p.add_argument('--net',type=Path)
    p.add_argument('--style',choices=('strict','salvage','free','local'),default='strict')
    p.add_argument('--intent',choices=('normal','blind','flip'),default='normal')
    p.add_argument('--retarget',action='store_true')
    for k,v in dict(goals=256,draws=64,batch=8,seed=7793,cap=0,temp=.88,penalty=2.5,
                    mix=12,bound=0.,pause=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    return p


if __name__=='__main__':run(parser().parse_args())

