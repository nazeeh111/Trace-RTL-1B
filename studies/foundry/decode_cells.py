"""Blindly propose a whole result-and-state graph for an instruction set.

No fixed adder and no lookup from a supplied instruction to a stored
circuit. The decoder emits gate tokens and references to prior wires.
A control word for every required mode is independently recovered.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY/'duplex'))
import weaver as gen
from weaver import (sha,raw,torch,np,json,Counter,resource,time,cpu,require,argparse,pack,
     unpack,read,restore,training,Spectrum,assignments,Instantiated,challenge,decode,stream,
     outcome_set,END,fee,code as prior)
from boundary import factors,Scan,tree
from play import Domain,find,layout,trace_key,cost
from capabilities import truth
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+prior().encode())


def boot():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


class Decoder:
    def __init__(self,file):
        self.digest=sha(file.read_bytes())
        self.network,self.header=gen.network(file)
        self.rules=Spectrum.make(map(tuple,self.header['modes']))

    def target(self,values):
        a=set(map(challenge,values))
        return self.rules.demand(a) if a<=set(self.rules.modes) else 0

    def draw(self,requests,draws,seed,**kw):
        require(1<=len(requests)<=256 and max(requests)<(1<<len(self.rules.modes))
              and min(requests)>=1,'domain')
        rng=np.random.default_rng(seed)
        return gen.write(self.network,self.header,self.rules,requests,draws,rng,**kw)


def bind(values,key,name='nearest',seed=6007):
    r=unpack(key)
    dom=Domain.make(values,key)
    state,assignment,actions,n,calls=find(dom,name,{},np.random.default_rng(seed))
    require(trace_key(state)==trace_key(layout(dom,assignment)),'binding error')
    cell=Instantiated.checked(values,r,assignment)
    return cell,dict(assign=assignment,steps=n,inferences=calls,price=cost(state))


def prepare(corpus):
    with np.load(corpus,allow_pickle=False) as f:
        x=f['x']
        mask=f['family'][:,0]>=26
        syntax={bytes(tokens[tokens!=END]) for tokens in x[mask]}
        outcomes={bytes(row) for row in f['family'][mask]}
        vocab=json.loads(f['meta'].tobytes())['modes']
        caps=gen.tasks(f['z'])[mask]
        pay=fee(f['fee'])[mask]
    return syntax,outcomes,caps,pay,vocab


def survey(a):
    boot()
    t=cpu()
    dec=Decoder(a.net)
    data=training(a.db,a.book,a.parents)
    require(sha(a.corpus.read_bytes())==dec.header['corpus'],'teacher corpus')
    known,families,caps,pay,vocab=prepare(a.corpus)
    require(vocab==dec.header['modes'],'different alphabet')
    groups=defaultdict(list)
    for i,(row,v,_) in enumerate(data):
        groups[dec.target(v)].append(i)
    print('requests',len(data),len(groups),len(groups.get(0,[])),len(known),len(families),flush=True)
    queries=sorted(set(groups)-{0})
    summary=Counter()
    log=[]
    for j in range(0,len(queries),a.batch):
        current=queries[j:j+a.batch]
        draws,counts=dec.draw(current,a.draws,a.seed+j,mask=a.mask,view=a.view)
        summary.update(counts)
        for q,offers in zip(current,draws,strict=True):
            references=(caps&q)==q
            optimum=int(pay[references].min()) if references.any() else None
            answers=[]
            for key,(index,charge,score) in offers.items():
                r=unpack(key)
                token=gen.stream(r)[0]
                family=bytes.fromhex(sha(outcome_set(key)))
                answers.append(dict(key=key.hex(),draw=index,charge=charge,logp=score,
                     chain=len(factors(r)),syntax=token in known,copied=family in families))
            summary.update(targets=1,solved=int(bool(answers)),requests=len(groups[q]),
                   covered=len(groups[q])*int(bool(answers)),feasible=int(optimum is not None),
                   unseen=sum(not k['copied'] for k in answers),
                   fresh=int(any(not k['copied'] for k in answers)),
                   new_min=int(any(k['charge']<(optimum or 10**5) for k in answers)),
                   chain=int(any(k['chain'] for k in answers)))
            log.append(dict(mask=q,rows=groups[q],floor=optimum,offers=answers))
        print(j,{k:round(v,4) for k,v in summary.items()},round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)
    a.out.write_bytes(raw(dict(code=code(),weights=dec.digest,seed=a.seed,draws=a.draws,
              parents=a.parents,mask=a.mask,view=a.view,stats=dict(summary),rows=log))+b'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('net','book','db','corpus','out'):p.add_argument(k,type=Path)
    for k,v in dict(draws=48,seed=20237,parents=256,batch=8).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--mask',choices=['proof','bare'],default='proof')
    p.add_argument('--view',choices=['normal','blind','flip'],default='normal')
    survey(p.parse_args())
