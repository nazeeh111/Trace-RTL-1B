"""One joint decision chooses a carry law, readout and backwards command.

The inclusion test is public and shared. The neural prediction is made
before a single ordered solve. The projection baseline gets the same
Boolean masks and may use a catalogue of prices for the individual
signals. A wider classical expansion is also available.
"""
from architect import (torch,batch,predict,load,blank,sha,raw,cpu,Path,np,require,Counter,PATHS,
            code as architecture)
from tensors import separate,pointers,clocks
from foldout import expand,Program,composition,space,tables,code as binding
from archive import menus,seed_set,run_card
from reverse import words
from types import SimpleNamespace
from dataclasses import dataclass


def code():return sha(Path(__file__).read_bytes()+(binding()+architecture()).encode())


class Generator:
    def __init__(self,path,precision='auto',future=None,hardware=None):
        self.net,meta=load(path,precision)
        self.options=SimpleNamespace(**meta['training'])
        if future is not None:self.options.future=float(future)
        if hardware is not None:self.options.hardware=float(hardware)
        self.meta=dict(sha=sha(path.read_bytes()),precision=precision,
             future=self.options.future,hardware=self.options.hardware,revision=code())

    @torch.inference_mode()
    def rank(self,q):
        scores=[]
        for i in range(0,q.size(),256):
            take=np.arange(i,min(i+256,q.size()))
            root,values=self.net(*batch([q],[take]))
            f=predict(root,values,self.options)
            require(torch.isfinite(f).all(),'invalid decisions')
            scores.append(f.numpy())
        m=np.concatenate(scores)
        if self.options.future==0:m[:,1:]=np.inf
        return m


def lower_bound(d,src):
    # Relax the joint relation to three independent cover problems.
    # Use the best admissible cost of each surface under this relaxation.
    roles=d.role[0]
    k=len(d.enc)
    n=len(roles)
    require(0<k<=400000 and 0<n<=96,'dimensions')
    legal=np.empty((k,n,6),np.uint32)
    pins=np.empty((k,n,3),np.uint16)
    # Materialize both indexed copies through the end of the native call.
    alphabet=clocks()[d.enc]
    signals=words()[d.ids]
    require(separate()(n,k,*pointers(roles,alphabet,signals,legal,pins))==0,'signatures')
    bounds=np.zeros((k,3),np.int32)
    unresolved=np.ones((k,3),bool)
    require((np.diff(src.price)>=0).all(),'nonmonotone catalogue')
    for m,p in zip(src.bank,src.price,strict=True):
        eligible=((pins&m)!=0).all(1)&unresolved
        bounds[eligible]=p
        unresolved[eligible]=False
        if not unresolved.any():break
    require(not unresolved.any(),'no partial assignment')
    return bounds.sum(1)


@dataclass
class Bundle:
    q:object
    tasks:dict
    w:int

    @classmethod
    def make(cls,values,w,lib,codes=(0,2,1)):
        d=blank(values,w,codes)
        return cls(d,{k:Program(values,k,lib) for k in codes},w)

    def proposed(self,method,seed,cap):
        d=self.q
        n=len(PATHS)
        prior,when=tables()
        if method=='bound':
            delta=lower_bound(d,next(iter(self.tasks.values())))
            order=np.lexsort((d.ids,when[d.ids,2],delta+prior[d.ids]))
            choices=order[:cap]*n
            scores=delta[order[:cap]]+prior[d.ids[order[:cap]]]
        elif method=='cheap':
            order=np.lexsort((d.ids,when[d.ids,2],prior[d.ids]))
            choices=order[:cap]*n
            scores=prior[d.ids[order[:cap]]]
        elif method=='random':
            choices=np.random.default_rng(seed).choice(d.size()*n,cap,replace=False)
            scores=np.zeros(len(choices))
        else:
            matrix=method.rank(d)
            flat=matrix.reshape(-1)
            # Stable ordering even when several commands have the same
            # quantized score. Break ties in vocabulary order.
            top=np.partition(flat,min(cap-1,len(flat)-1))[min(cap-1,len(flat)-1)]
            take=np.flatnonzero((flat<=top)&np.isfinite(flat))
            choices=take[np.argsort(flat[take],kind='stable')[:cap]]
            scores=flat[choices]
        return [(int(d.enc[j//n]),int(d.ids[j//n]),int(j%n),float(t)) for j,t in
                 zip(choices,scores,strict=True)]

    def finish(self,plan):
        prices,_=tables()
        seen=set()
        cases=[]
        records=[]
        for j,(k,x,index,p) in enumerate(plan):
            require(0<=index<len(PATHS) and 0<=x<len(space()),'illegal query')
            task=self.tasks[k]
            path=PATHS[index]
            rows,_,_=task.run([x],[path])
            r=rows[0]
            event=dict(order=j,encoding=k,index=x,command=index,policy=p,fee=int(r[0]))
            records.append(event)
            if r[0]<0:continue
            b=task.lower(x,path,r)
            trigger=sha(raw([b.encoding,b.decoder.state(),b.witness,b.initial,b.enable,b.terminal,b.cols]))
            event.update(logic=trigger,charge=int(prices[x]+r[0]))
            if trigger in seen:continue
            seen.add(trigger)
            estimate=composition(b,self.w)
            event.update(estimate=estimate)
            cases.append((b,event))
        return cases,records

    def wider(self,seed,breadth=6):
        prices,_=tables()
        offers=[]
        attempts=0
        for k,task in self.tasks.items():
            ids,rows,priority=menus(task)
            selected=seed_set(ids,rows,priority,seed+k,breadth)
            targets=[int(ids[j]) for j,_ in selected]
            full=run_card(task,targets)
            attempts+=len(ids)+len(targets)*len(PATHS)
            values=full[:,:,0]
            costs=np.where(values>=0,values,10000)+prices[targets,None]
            x,op=np.unravel_index(costs.argmin(),costs.shape)
            offers.append((k,targets[x],int(op),int(costs[x,op])))
        return sorted(offers,key=lambda t:t[-1]),attempts

    def act(self,method,cap,seed):
        t=cpu()
        if method=='wide':rows,extra=self.wider(seed)
        else:rows=self.proposed(method,seed,cap);extra=0
        build=cpu()-t
        options,events=self.finish(rows)
        candidates={}
        if options:
            if not options[0][1]['order']:candidates['first']=options[0]
            candidates['valid']=options[0]
            candidates['best']=min(options,key=lambda p:p[1]['estimate'])
            candidates['ticks']=min(options,key=lambda p:p[1]['charge'])
        return candidates,dict(proposals=events,requests=extra+len(rows),prediction=build,cpu=cpu()-t)
