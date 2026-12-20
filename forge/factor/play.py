"""Roll out frozen policies and compare to exact maximal-factor values."""
from incidence import Policy,score_moves,torch
from divide import ROOT,load,token,moves,bits,reduce_pair
from teach_factor import save
from package import sha
from pathlib import Path
from collections import Counter
import math,hashlib,json,random,sqlite3,argparse,time,resource

def rollout(cases,policy,batch):
    trials=[]
    for offset in range(0,len(cases),batch):
        active={}
        saved=Counter()
        for i,(tag,kind,columns,reference) in enumerate(cases[offset:offset+batch]):
            active[i]=columns
        actions=0;rounds=0
        while active:
            idx=[];plans=[];states=[]
            for i,x in list(active.items()):
                choices=list(moves(x))
                if not choices:del active[i];continue
                idx.append(i);plans.append(choices);states.append(x)
                actions+=len(choices);rounds+=1
            if not idx:break
            if isinstance(policy,str):
                scores=[score_moves(x,c,policy) for x,c in zip(states,plans,strict=True)]
            else:scores=[v.tolist() for v in policy.batch(states,plans)]
            for i,x,choices,values in zip(idx,states,plans,scores,strict=True):
                a,b,p=choices[max(range(len(values)),key=values.__getitem__)]
                saved[i]+=p.bit_count()-1
                active[i]=reduce_pair(x,a,b,p)
        for i,(tag,family,x,cost) in enumerate(cases[offset:offset+batch]):
            if saved[i]>cost:raise ArithmeticError('teacher bound')
            trials.append((tag,family,cost,saved[i]))
        yield trials,rounds,actions
        trials=[]

def measure(cases,policy,batch):
    start=time.process_time();tic=time.monotonic()
    stats=Counter()
    totals={}
    failures=[]
    h=hashlib.sha256()
    seq=[]
    for outcomes,r,a in rollout(cases,policy,batch):
        stats.update(actions=a,decisions=r)
        for tag,kind,best,actual in outcomes:
            row=dict(n=1,optimal=int(best==actual),oracle=best,saved=actual,gap=best-actual)
            stats.update(row)
            totals.setdefault(kind,Counter()).update(row)
            seq.append(actual)
            h.update(str((tag,actual)).encode())
    return dict(stats,families=totals,transcript=h.hexdigest(),cpu=time.process_time()-start,
                wall=time.monotonic()-tic,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),seq

def main(args):
    torch.set_num_threads(1)
    with sqlite3.connect(f'file:{args.data}?mode=ro',uri=True) as db:
        if db.execute('select code from info').fetchone()!=(token(),):raise ValueError('teacher')
        vals=load(db)
    cases=[(tag,k,x,max(values)) for t,k,tag,x,values in vals if t==args.fold]
    cases.sort()
    if args.count:
        if len(cases)<args.count:raise ValueError('insufficient data')
        cases=cases[:args.count]
    header=dict(batch=args.batch,fold=args.fold,teacher=token(),file=sha(Path(__file__)),
                manifest=hashlib.sha256(repr(cases).encode()).hexdigest(),size=len(cases))
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/'report.json'
    report=json.loads(path.read_text()) if path.exists() else dict(inputs=header,arms={})
    if header!=report['inputs']:raise ValueError('conditions')
    def run(name,model,identity):
        part=args.out/(name+'.json')
        if name in report['arms']:
            row=report['arms'][name]
            if row['identity']!=identity or row['choices']!=sha(part):raise ValueError('arm')
            return json.loads(part.read_text())
        s,seq=measure(cases,model,args.batch)
        save(part,seq)
        for baseline in ('greedy','equal','lookahead'):
            if baseline in report['arms']:
                prev=json.loads((args.out/(baseline+'.json')).read_text())
                dif=[u-v for u,v in zip(seq,prev,strict=True)]
                s['versus-'+baseline]=dict(gates=sum(dif),better=sum(x>0 for x in dif),worse=sum(x<0 for x in dif))
        report['arms'][name]=dict(s,identity=identity,choices=sha(part))
        save(path,report)
        print(name,'optimal',s['optimal'],'of',s['n'],'saved',s['saved'],'regret',s['gap'],'cpu',round(s['cpu'],3),flush=True)
        return seq
    for label in ('greedy','equal','lookahead'):run(label,label,label)
    for name,filename,mode in args.arm:
        if mode not in ('float','int8','mask') or not name.replace('-','').isalnum():raise ValueError('label')
        run(name,Policy(filename,int8=mode=='int8',mask=mode=='mask'),[sha(filename),mode])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('data','out'):p.add_argument(name,type=Path)
    p.add_argument('--fold',choices=['mixed','dev'],default='mixed')
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--count',type=int,default=0)
    p.add_argument('--arm',nargs=3,action='append',default=[])
    main(p.parse_args())
