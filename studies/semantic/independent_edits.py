"""Replay every submitted edit, check the complete held-out label sets
and report the locked first-attempt endpoint separately from retries.

The independent interpreter below operates on big-integer columns for
(A, B, state, old controls, enable). Insert the mux at the specified pin,
all-use site or output. No derivatives, effect tables or model scores
enter this interpreter. The experiment is restricted to repairable edits.
"""
from edge_audit import (boot,plan,verify,raw,sha,require,Path,SEEDS,MODES,Counter,defaultdict,
                       json,gzip,argparse,torch,np,restore,N,VOLUME)
from edge_train import unpack,goal
from release_check import LOCK,ROOT
from types import SimpleNamespace


def sites(r):
    head=4+r.pins
    fanout=Counter()
    for op,a,b,c in r.gates:
        fanout.update(v//2 for v in ((a,b,c) if op==2 else (a,b)))
    fanout.update(v//2 for v in r.roots)
    for i,(op,a,b,c) in enumerate(r.gates,head):
        for j,literal in enumerate((a,b,c) if op==2 else (a,b)):
            yield i,j,literal//2
        if fanout[i]>1:yield i,3,i
    for j,v in enumerate(r.roots):
        yield head+len(r.gates),j,v//2


def replay(r,edits):
    n=3+r.pins+1
    length=1<<n
    mask=(1<<length)-1
    # A column for bit j consists of 2**j zeros followed by 2**j ones.
    pattern=[(mask//((1<<(1<<j))+1))<<(1<<j) for j in range(n)]
    enable=pattern[-1]
    old=mask^enable
    holes=list(sites(r))
    def run(site=None,tap=None):
        x=[0]+pattern[:-1]
        def read(lit):
            require(0<=lit<2*len(x),'unbound signal')
            return x[lit//2]^(mask if lit&1 else 0)
        def patch(i,j,before):
            if site is None or (i,j)!=site[:2]:return before
            require(before==x[site[2]],'different intervention source')
            return (before&old)|(read(tap)&enable)
        def signed(i,j,pin):
            return patch(i,j,x[pin//2])^(mask if pin&1 else 0)
        for op,a,b,c in r.gates:
            require(op in (0,1,2),'bad gate')
            i=len(x)
            u,v=signed(i,0,a),signed(i,1,b)
            w=u&v if op==0 else u^v if op==1 else v^(u&(v^signed(i,2,c)))
            x.append(w)
            if site and site[:2]==(i,3):
                require(tap//2<=i,'cyclic fanout')
                x[i]=patch(i,3,w)
        return tuple(signed(len(x),t,k) for t,k in enumerate(r.roots))
    gold=run()
    count=length//16
    enabled=defaultdict(set)
    for j,(hole,tap) in enumerate(edits.tolist()):
        after=run(holes[hole],tap)
        require(all(((u^v)&old)==0 for u,v in zip(after,gold,strict=True)),'disabled function changed')
        y,z=[(s>>(length//2)).to_bytes(count,'little') for s in after]
        for u,v in zip(y,z,strict=True):
            enabled[u+256*v].add(j)
    return enabled,length*len(edits)


def flip(h):
    def swap(x):return ((x&15)<<4)|(x>>4)
    return swap(h&255)+256*(swap(h>>8)^255)


def independent(data,cases):
    parents=sorted({p for p,h in cases})
    counted=Counter()
    legal={}
    for i in parents:
        actions,_=data.rows(i)
        exact,assignments=replay(unpack(data.keys[i]),actions)
        _,_,expected=data.episode(i)
        counted.update(parents=1,programs=len(actions),assignments=assignments)
        for h,v in expected.items():
            answers=exact[h]|exact[flip(h)]
            require(answers and answers==set(v),'different list of valid circuits')
            legal[i,h]=answers
            counted.update(requests=1,answers=len(answers),total=len(actions))
    require(set(legal)==set(cases) and counted['requests']==N,'coverage')
    return legal,dict(counted)


@torch.inference_mode()
def audit(path,folder,cases,header,data,legal):
    records={}
    submitted=0
    reranked=0
    sample={cases[i] for i in range(0,N,97)}
    for key,item in header['arms'].items():
        book=json.loads(gzip.decompress((path/(key+'.json.gz')).read_bytes()))
        require(book['key']==key and book['seal']==LOCK,'different plan')
        info=book['statistics']
        verify(book['entries'],info)
        ranks={}
        net,meta=restore(folder/key/'net.int8.safetensors')
        for i,h,r,seq in book['entries']:
            require((i,h) in legal and (i,h) not in ranks,'wrong sample')
            valid=legal[i,h]
            actions,_=data.rows(i)
            require(r<len(actions) and all(0<=a<len(actions) and
                    ((a in valid)==(j==r)) for j,a in enumerate(seq)),'bad submitted circuit')
            if (i,h) in sample:
                signals,_,_=data.episode(i)
                x=torch.from_numpy((signals[:,None,:,:]|goal(h)[None,:,None,:]).astype(np.int64))
                ordering=np.argsort(-net.rank(x).numpy(),kind='stable')
                require(list(ordering[:len(seq)])==seq and next(j for j,v in enumerate(ordering)
                       if v in valid)==r,'quantized readout')
                reranked+=1
            ranks[i,h]=r
            submitted+=len(seq)
        require(set(ranks)==set(legal),'missing reports')
        records[key]=dict(first=info['first'],three=info['three'],eight=info['eight'],
            mean_rr=round(info['mrr']/N,9),checked=info['checked'],local=item['local']['correct'],
            cpu=book['cpu'],wall=book['wall'],peak_kib=book['peak_kib'])
    return records,submitted,reranked


def run(a):
    boot()
    args=SimpleNamespace(data=ROOT/'edits.npz',folder=ROOT/'models')
    header,data,cases=plan(args)
    require(sha(raw(header))==LOCK and (ROOT/'audit.json').read_bytes()==raw(header)+b'\n','plan')
    legal,census=independent(data,cases)
    print('independent interpreter',census,flush=True)
    results,total,rechecks=audit(a.path,args.folder,cases,header,data,legal)
    for mode in MODES:
        models=[results[mode+'-'+str(seed)] for seed in SEEDS]
        print(mode,[v['first'] for v in models],*[round(100*sum(v[k] for v in models)/(N*3),4)
            for k in ('first','three','eight')],round(sum(v['mean_rr'] for v in models)/3,6),
            [v['local'] for v in models])
    print('reports',total,'INT8 ranking checks',rechecks,'cpu',round(sum(v['cpu'] for v in results.values()),4),
          'peak KiB',max(v['peak_kib'] for v in results.values()))
    summary=dict(lock=LOCK,counts=census,records=results,submitted=total,rechecks=rechecks)
    b=raw(summary)+b'\n'
    f=a.path/'summary.json'
    if a.write and not f.exists():f.write_bytes(b)
    require(f.read_bytes()==b,'mismatched report')
    print('verified',sha(b))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('--write',action='store_true')
    run(p.parse_args())
