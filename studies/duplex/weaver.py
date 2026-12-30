"""Construct both outputs and all pin connections of a shared DAG.

One candidate consumes one presampled noise trajectory even on failure.
All complete candidates face a separate truth table computation. A cell
can be lowered only after binding every instruction of the caller.
"""
from fork import (Path,np,sha,raw,json,require,read,restore,unpack,pack,assignments,
          training,Program,truth,Spectrum,Instantiated,validate,torch,cpu,resource,Counter,
          argparse,challenge,CELLS,PIN_LIMIT,code as model_id,Machine,STEPS,START,END,NT,META,
          BLOCK,PIN,WIRE,NODE,ARGS,alphabet,decode,outcome_set,stream,condition,open_net,
          time,read_corpus,nn,F,Scribe,describe,math,os,save_file,safe_open,FEES,frontier,
          tasks,io,zlib,sqlite3,Writer,evidence,load)
from imagine import sample_inputs,restrict,Corpus,Domain,nearest,make,factors,code as reference
from descend import fee,key_for,db_open,fetch
from repair import novelty
from dataclasses import dataclass
from collections import defaultdict
import gzip
from capabilities import Rule


def code():return sha(Path(__file__).read_bytes()+(model_id()+reference()).encode())


def network(file):
    with safe_open(str(file),framework='pt',device='cpu') as f:
        meta=f.metadata()
    if 'trace' in meta:
        net,info=load(file)
        return net,info['info']['setup']
    net,info=open_net(file)
    return net,info['info']['recipe']


def specify(mask,modes):
    return np.array([(int(mask)>>i)&1 for i in range(len(modes))],np.float32)


def unique_context(modes,prefix):
    # Repeated early decisions in a population only need one symbolic
    # pass. Separate proofs of each final circuit are still required.
    if prefix.shape[1]==0:
        ids=np.zeros(len(prefix),int)
        unique=prefix[:1]
    else:
        scalar=prefix.view(np.dtype((np.void,prefix.shape[1]))).reshape(-1)
        vals,at,ids=np.unique(scalar,return_index=True,return_inverse=True)
        unique=prefix[at]
    ctx,v=frontier(modes,unique)
    return ctx[ids],v[ids],len(unique)


@torch.inference_mode()
def write(net,meta,rules,wanted,draws,rng,mask='proof',view='normal',ceiling=46,temperature=.86,
          force=None):
    modes=meta['modes']
    require(tuple(map(tuple,modes))==rules.modes and 0<len(modes)<=32 and mask in ('proof','bare') and
            view in ('normal','blind','flip') and len(wanted)>0 and 1<=draws<=4096
            and temperature>0 and 0<ceiling<=100,'request')
    goals=np.array(wanted,np.uint32)
    require(((goals>0)&(goals<=((1<<len(modes))-1))).all(),'unsupported mode')
    t=time.process_time()
    shared=np.array([specify(int(k),modes) for k in goals])
    requested=np.repeat(shared,draws,axis=0)
    spec=meta.get('config',dict(mode='full'))
    cond,price=sample_inputs(requested,spec,rng,view)
    pivot=torch.tensor([40.,5.,2.] if force is None else force)
    require(pivot.shape==(3,),'goal tuple')
    cond[::draws,-3:]=(pivot-torch.tensor([40.,5.,2.]))/torch.tensor([5.,2.,2.])
    n=len(requested)
    z=np.repeat(goals,draws,axis=0)
    # Stream draw noise once per step, always in original request order.
    ids=np.arange(n)
    prev=torch.full((n,1),START,dtype=torch.long)
    x=np.full((n,STEPS),END,np.uint8)
    hidden=None
    done=np.zeros(n,bool)
    score=np.zeros(n,np.float64)
    counts=Counter()
    for j in range(STEPS+1):
        paths=np.ascontiguousarray(x[ids,:j])
        before=time.process_time()
        ctx,v,num=unique_context(modes,paths)
        counts.update(proof_s=time.process_time()-before,frontiers=num)
        finished=ctx[:,0]==2
        done[ids[finished]]=True
        rows=np.flatnonzero(~finished)
        if not len(rows):break
        require(j<STEPS,'instruction budget')
        keep=torch.from_numpy(rows)
        ids=ids[rows]
        prev=prev.index_select(0,keep)
        cond=cond.index_select(0,keep)
        if hidden is not None:hidden=tuple(h.index_select(1,keep) for h in hidden)
        ctx=ctx[rows]
        v=v[rows].astype(np.uint32)
        meta0=torch.from_numpy(ctx[:,None])
        before=time.process_time()
        if isinstance(net,Writer):
            facts=evidence(v[:,None],z[ids])
            p,_,hidden=net(prev,meta0,cond,torch.from_numpy(facts),hidden)
        else:p,_,hidden=net(prev,meta0,cond,hidden)
        counts['net_s']+=time.process_time()-before
        logits=p[:,0].numpy()/temperature
        require(np.isfinite(logits).all(),'nonfinite network')
        restrict(logits,ctx.astype(int),ceiling)
        if mask=='proof':
            bad=v&z[ids,None]!=z[ids,None]
            logits[bad]=-np.inf
        noise=rng.gumbel(size=(n,NT))
        noise[::draws]=0.
        actual=np.flatnonzero(np.isfinite(logits).any(1))
        counts['blocked']+=len(ids)-len(actual)
        if not len(actual):break
        choice=torch.from_numpy(actual)
        cond=cond.index_select(0,choice)
        hidden=tuple(h.index_select(1,choice) for h in hidden)
        ids=ids[actual]
        logits=logits[actual]
        actions=(logits+noise[ids]).argmax(1)
        x[ids,j]=actions
        score[ids]+=logits[np.arange(len(ids)),actions]-np.logaddexp.reduce(logits,axis=1)
        prev=torch.from_numpy(actions[:,None])
        counts['steps']+=len(ids)
    counts['finished']=int(done.sum())
    require(counts['finished']+counts['blocked']==n,'missing attempts')
    generated=time.process_time()
    verified={}
    legal={}
    byword=[{} for _ in goals]
    for i in np.flatnonzero(done):
        path=bytes(x[i,x[i]!=END])
        if path not in verified:
            key=pack(decode(path))
            require(unpack(key).cost<=ceiling,'budget')
            verified[path]=key
        key=verified[path]
        legal[int(i)]=key
    order=list(verified.values())
    if order:
        measured=rules.evaluate(order)
        labels={value:(int(bits),int(pay)) for value,bits,pay in
                zip(order,measured.masks[:,0],fee(measured.meta),strict=True)}
        for i,value in legal.items():
            cap,cost=labels[value]
            target=int(z[i])
            if cap&target!=target:
                require(mask=='bare','false positive from prefix filter')
                counts['illegal']+=1
                continue
            b,r=divmod(i,draws)
            counts['valid']+=1
            if not r:counts['greedy']+=1
            if value not in byword[b]:
                byword[b][value]=(r,cost,float(score[i]))
    counts['unique']=sum(map(len,byword))
    counts['generate_s']=generated-t
    counts['audit_s']=time.process_time()-generated
    return byword,dict(counts)


def suite(corpus,subset='new'):
    """Internal development only. Full semantic tables disjoint between
    fitting and validation. A larger training profile can still solve a
    held-out subset, so always include exhaustive retrieval.
    """
    with np.load(corpus,allow_pickle=False) as d:
        cfg=json.loads(d['meta'].tobytes())
        fee0=fee(d['fee'])
        fs=d['family']
        paths=d['x']
        caps=tasks(d['z'])
    fit=fs[:,0]>=26
    require(not {bytes(b) for b in fs[fit]}.intersection(bytes(b) for b in fs[~fit]),'family overlap')
    known=set(caps[fit].tolist())
    fit_caps=caps[fit]
    fit_fee=fee0[fit]
    goals=sorted(set(caps[~fit].tolist()))
    bank=Corpus({bytes(x[x!=END]) for x in paths[fit]},{bytes(t) for t in fs[fit]},
                fit_fee,fit_caps,paths[fit])
    results=[]
    for mask in goals:
        if subset=='new' and mask in known:continue
        truth=int(fee0[(caps==mask)&~fit].min())
        best=bank.floor(mask)
        require(best is not None,'no universal train solution')
        if subset=='lower' and truth>=best:continue
        results.append(dict(target=mask,floor=best,example=truth,known=mask in known))
    return bank,results,cfg


def summarize(trials,draws):
    count=Counter()
    for obj in trials:
        all_=[v for v in obj['candidates'] if v[0]<draws]
        floor=obj['floor']
        count.update(n=1,solved=int(bool(all_)),valid_unique=len(all_),
                     novel=sum(v[2]==2 for v in all_),
                     any_novel=int(any(v[2]==2 for v in all_)))
        if all_:
            win=min(all_,key=lambda t:(t[1],t[0]))
            best=win[1]
            count.update(match=int(best<=floor),beat=int(best<floor),
                         lower_cost=int(best//1024<floor//1024),recovered=int(best<=obj['example']),
                         winner_novel=int(win[2]==2),net_price=(floor-best)/1024.,
                         bank_gain=max(floor-best,0)/1024.)
    return dict(k=draws,**count)


def trial(a,prepared=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.process_time()
    bank,rows,meta=prepared or suite(a.corpus,a.subset)
    net,info=network(a.model)
    require(info['corpus']==sha(a.corpus.read_bytes()) and info['modes']==meta['modes'],'pretraining corpus')
    settings=dict(version=code(),corpus=info['corpus'],net=sha(a.model.read_bytes()),
          controls={k:getattr(a,k) for k in ('subset','limit','batch','draws','view','mask','temperature',
                  'ceiling','seed','sample')})
    print('settings',sha(raw(settings)),settings,flush=True)
    require(a.limit>=0 and a.draws>=1 and a.batch>=1,'batch')
    ids=np.random.default_rng(a.sample).permutation(len(rows))[:a.limit or len(rows)]
    goals=[rows[i] for i in ids]
    rules=Spectrum.make(map(tuple,info['modes']))
    rng=np.random.default_rng(a.seed)
    count=Counter()
    out=[]
    for i in range(0,len(ids),a.batch):
        group=goals[i:i+a.batch]
        candidates,computation=write(net,info,rules,[r['target'] for r in group],a.draws,rng,
                                     a.mask,a.view,a.ceiling,a.temperature)
        count.update(computation)
        for wanted,made in zip(group,candidates,strict=True):
            designs=[]
            for value,(j,c,s) in made.items():
                designs.append((j,c,novelty(value,bank),value.hex(),round(s,7)))
            if designs:
                # Check the cheapest candidate against the Python
                # semantic definition, independently of prefix execution.
                best=min(designs,key=lambda y:(y[1],y[0]))
                cell=unpack(bytes.fromhex(best[3]))
                mode=tuple(Rule(0,y,n,0,0) for h,(y,n) in enumerate(rules.modes) if wanted['target']>>h&1)
                building=assignments(cell,mode)
                Instantiated.checked(mode,cell,[building[t][0] for t in mode])
            out.append(dict(wanted,candidates=designs))
        if i//a.batch%16==0:print('progress',len(out),dict(count),flush=True)
    metrics=[summarize(out,d) for d in sorted(set(k for k in (1,4,16,64,256,a.draws) if k<=a.draws))]
    measured=time.process_time()-start
    receipt=dict(metrics=metrics,cpu=measured,peak_kib=resource.getrusage(0).ru_maxrss,
                 stats=dict(count),settings=settings,trials=out)
    for v in metrics:print(v,flush=True)
    print('stats',dict(count),round(measured,4),receipt['peak_kib'],flush=True)
    temp=a.out.with_suffix('.part')
    temp.write_bytes(gzip.compress(raw(receipt),compresslevel=4,mtime=0))
    os.replace(temp,a.out)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('corpus','model','out'):p.add_argument(k,type=Path)
    for k,v in dict(batch=8,draws=64,ceiling=46,temperature=.86,seed=5999,limit=0,sample=4404).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--subset',choices=('new','lower','all'),default='new')
    p.add_argument('--view',choices=('normal','blind','flip'),default='normal')
    p.add_argument('--mask',choices=('proof','bare'),default='proof')
    return p


if __name__=='__main__':
    trial(parser().parse_args())

