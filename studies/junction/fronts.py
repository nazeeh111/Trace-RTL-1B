"""Check whether changing the carry schedule can rescue 32-bit timing.

Never screen by measured cost. Freeze all nominees jointly, including
the stronger fixed retrieval competitor, then prove, map and price.
"""
from lessons_join import (Path,Author,Policy,Moves,Counter,sha,raw,require,argparse,torch,
   np,boot,count,read,code,gates,bind,cpu,time,resource,outcome,stamp,certify,oracle,fixed,
   decode,build,Circuit,encode,gen,digest,random)
from operators import fixture,factors
from rollouts import unpack
import zlib,sqlite3
import lanes
from collections import defaultdict


def scores(options,net):
    labels={}
    ids=list(options)
    for j in range(0,len(ids),12):
        bunch={h:options[h] for h in ids[j:j+12]}
        data=lanes.encode(bunch,net)
        for h,(p,x,shape) in data.items():
            labels[h]=p.tolist()
    return labels


def explore(policy,ops,moves,w):
    k=w.bit_length()-1
    graphs={}
    rows=defaultdict(list)
    seen={}
    for mode in ('reverse','separate','pass','carry','inject'):
        vals=moves.demands(ops,mode)
        if vals not in seen:seen[vals]=policy.decode(vals,w,True)[0]
        for rank,(key,*_) in enumerate(seen[vals]):
            inst,_=bind(vals,key)
            offset=int(bool(factors(inst.rule)))
            for style,cut in (('2',0),('bk',0),('3',offset),('2',offset),('sk',0)):
                block,shape=gates(inst,style,w,cut)
                for pos in ([2,3] if mode in ('carry','inject','separate') else [k//2]):
                    g=build(ops,moves,block,shape,w,fixed(w,pos),mode)
                    h=sha(g.binary())
                    graphs[h]=g
                    rows[mode].append((h,rank,style,cut,pos))
    return graphs,rows


def run(a):
    boot()
    t=cpu()
    ops,moves=fixture(32)
    ref=oracle(ops,moves,32)
    graphs={}
    rosters={}
    for case,path in (('write',a.file),('library',a.library)):
        policy=Author(path,Policy(source=case,width=64,limit=a.count))
        data,rows=explore(policy,ops,moves,32)
        graphs.update(data)
        rosters.update({case+'.'+k:v for k,v in rows.items()})
        print('generated',case,len(data),cpu()-t,flush=True)
    net=lanes.load(lanes.WEIGHT,'dequant')[0]
    prices=scores(graphs,net)
    chosen={}
    tickets={}
    for tag,pool in rosters.items():
        def prioritize(h):
            area,delay=prices[h][1]
            return np.log(area)+.08*np.logaddexp(0.,(delay-1.94)/.045)
        addresses={entry[0]:entry for entry in pool}
        order=sorted(addresses,key=prioritize)
        names=[order[0],min(order,key=lambda h:prices[h][1][1]),min(order,key=lambda h:graphs[h].score()[1])]
        selected=list(dict.fromkeys(names+order))[:3]
        tickets[tag]=[addresses[h] for h in selected]
        chosen.update({h:graphs[h] for h in selected})
    print('sealed',sha(raw(tickets)),len(chosen),cpu()-t,flush=True)
    for h,g in chosen.items():certify(ref,g)
    measured=outcome(chosen)
    for name,vertices in tickets.items():
        for j,(h,rank,style,offset,pos) in enumerate(vertices):
            item=measured[h]
            print(name,j,rank,style,offset,pos,graphs[h].score(),
                  [round(x,3) for x in prices[h][1]],item.get('area'),item.get('slack'),flush=True)
    a.out.write_bytes(raw(dict(engine=sha(Path(__file__).read_bytes()),learner=digest(a.file),
          teacher=digest(a.library),technology=stamp(),tickets=tickets,
          prior={h:prices[h] for h in chosen},addresses=len(graphs),measured=measured,
          cpu=cpu()-t))+b'\n')
    print('completed',cpu()-t,resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('file','library','out'):p.add_argument(k,type=Path)
    p.add_argument('--count',type=int,default=5)
    run(p.parse_args())
