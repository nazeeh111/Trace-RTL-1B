"""Decode an area/deadline Pareto set from the learned interval model.

A block ending at bit i transforms incident state arrival d to
max(d+step,local+(length-1)*inner). Because all transient arrivals
within the block are bounded by the terminal, the arrival of the
terminal is sufficient for the next choice and for the output deadline.
All later block costs are independent of prior choices. It is safe to
remove a partial sequence dominated in both charge and arrival at i.
This dominance proof applies only to the predictor, never to real STA.
"""
from arrival import (coordinates,nn,torch,math,features,np,interpret,read_policy,
                     require,Path,raw,sha,code as operators)
from chunks import programmed,generate,random,load,db_open,restore,zlib,assign,unpack,json,argparse,cpu
from dataclasses import dataclass
from itertools import product


def code():return sha(Path(__file__).read_bytes()+operators().encode())


@dataclass(frozen=True,slots=True)
class State:
    cost:float
    arrival:float
    actions:tuple

    def order(self):return self.cost,self.arrival,self.actions


def keep(rows):
    best=float('inf')
    for v in sorted(rows,key=State.order):
        if v.arrival<best:
            best=v.arrival
            yield v


def rules(op,local,produce,max_width,roles):
    for length in range(1,max_width+1):
        for j in roles:
            if length==1 and j>=2:continue
            step,fan,setup,inner,load,fold,join=op[j]
            delay=step+fan*math.log2(length)
            base=local+setup+inner*(length-1)+load*(length>1)
            area=(join+produce)*length+(length-1)*fold
            yield (length,j),area,delay,base


def extend(plan,u):
    act,area,delay,base=u
    return State(plan.cost+area,max(plan.arrival+delay,base),plan.actions+(act,))


def solve(width,flag,state,op,max_width=6,roles=(0,1,2,3),prune=True):
    start,local,read,extra,gate,global_,produce,emit,pin=state
    choices=list(rules(op,local,produce,min(width-1,max_width),roles))
    rows=[[State(global_+emit*width+pin,start,())]]
    generated=0
    for n in range(1,width):
        options=[extend(r,u) for u in choices if u[0][0]<=n for r in rows[n-u[0][0]]]
        generated+=len(options)
        rows.append(list(keep(options)) if prune else options)
    finish=[State(q.cost,max(gate,q.arrival+read+extra*flag),q.actions) for q in rows[-1]]
    return list(keep(finish)) if prune else finish,generated


def best(rows,target):
    valid=[r for r in rows if r.arrival<=target]
    return min(valid,key=State.order) if valid else min(rows,key=lambda x:(x.arrival,x.cost,x.actions))


def fixed():
    # Simple additive timing and area baseline with the same action
    # grammar, solver and objective as the learned model.
    return [.52,.62,.13,.095,.64,15.,4.,6.,1.5],[[.046,.006,.054,.055,.07,1.65,1.9]]*4


@torch.no_grad()
def coefficients(net,x):
    a,b=net.tensor(torch.from_numpy(x)[None])
    return a[0].tolist(),b[0].tolist()


@torch.no_grad()
def predict(net,width,modes,expr,deadline,**opts):
    x=features(width,modes,expr)
    y=fixed() if net is None else coefficients(net,x)
    pareto,count=solve(width,bool(x[7]),*y,**opts)
    proposal=best(pareto,deadline)
    return programmed(proposal.actions),dict(area=proposal.cost,delay=proposal.arrival,states=count,
             frontier=len(pareto),deadline=deadline,feasible=proposal.arrival<=deadline)


def same(a,b):
    return abs(a.cost-b.cost)<1e-7 and abs(a.arrival-b.arrival)<1e-8


def test(a):
    from arrival import Arrival
    torch.manual_seed(7)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net=Arrival().eval()
    s=cpu()
    total=checks=0
    with torch.no_grad():
        for n in range(1,8):
            for flag in (False,True):
                x=torch.rand(1,36)
                x[:,7]=int(flag)
                state,op=net.tensor(x)
                vals=state[0].tolist(),op[0].tolist()
                front,_=solve(n+1,flag,*vals)
                all_,count=solve(n+1,flag,*vals,prune=False)
                exhaustive=list(keep(all_))
                for entry in exhaustive:
                    require(any(same(r,entry) for r in front),'missing policy')
                for entry in front:
                    require(any(same(r,entry) for r in exhaustive),'invalid policy')
                for i in range(0,len(all_),256):
                    rows=all_[i:i+256]
                    plans=torch.tensor([[coordinates(r.actions) for r in rows]])
                    area,t=net(x,plans)
                    exact=torch.tensor([[r.cost,r.arrival] for r in rows])
                    calc=torch.stack((area[0].sum(-1),t[0].amax(-1)),1)
                    torch.testing.assert_close(calc,exact,atol=2e-5,rtol=3e-6)
                    total+=len(rows)
                for due in np.linspace(.25,2.5,17):
                    require(same(best(front,due),best(exhaustive,due)),'constraint')
                    checks+=1
    print('enumerated',total,'decisions',checks,'cpu',cpu()-s,flush=True)
    b=load(a.book)
    db=db_open(a.data)
    for i,q in db.execute('select idx,item from attempts where fold="train" order by idx limit 6'):
        rec=json.loads(zlib.decompress(q))
        r=b['parts']['train'][i]
        t=rec['local']
        v=assign(restore(r),t['bits'])
        schedule,info=predict(net,r['width'],v,unpack(t['expr']),1.85)
        print(i,info,schedule['actions'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','data'):p.add_argument(k,type=Path)
    test(p.parse_args())
