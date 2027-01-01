"""Emit a new feasible internal operation table using a separable learned cost.

Decoding conditions on a complete combinational two-pin cell. It executes
the same exact gate grammar for every treatment. The network is queried
on partial truth columns, never on the completed candidate representation.
The solver may create a table absent from any training nomination rule.
"""
from collections import Counter
from pathlib import Path
import closed_assignment as assignment
import closed_column as col
import closed_energy as energy
import closed_provider as api
import closed_rebind as rb
from closed_energy import (check,torch,np,sha,raw,json,SCALE,cpu,restore,bytes_model)

CONTROLS=('nearest','phase','simple')
DEFAULT_LIMIT=50000


def code():
    return sha(Path(__file__).read_bytes()+
               (energy.code()+sha(Path(api.__file__).read_bytes())).encode())


def grouped(frames,max_columns=8192,max_tasks=128):
    batch=[]
    size=0
    for j,f in enumerate(frames):
        choices=assignment.reachable(f.rows,len(f.pins))
        n=sum(map(len,choices))
        if batch and (size+n>max_columns or len(batch)>=max_tasks):
            yield batch
            batch=[]
            size=0
        batch.append((j,f,choices))
        size+=n
    if batch:yield batch


class Matrix:
    def __init__(self,batch):
        self.batch=batch
        bits=len(batch[0][1].pins)
        self.bits=bits
        total=sum(sum(map(len,entries)) for _,_,entries in batch)
        addresses=np.zeros((total,2),np.int64)
        vectors=np.zeros((total,col.C),np.float16)
        n=0
        for k,(_,f,items) in enumerate(batch):
            check(len(f.pins)==bits,'mixed pin count')
            for pin,options in enumerate(items):
                for x in options:
                    addresses[n]=(k,pin)
                    vectors[n]=f.column(pin,x)
                    n+=1
        check(n==total and np.isfinite(vectors).all(),'truth embedding')
        self.inputs=torch.from_numpy(np.asarray([f.device for _,f,_ in batch],np.float16)).float()
        self.pins=torch.from_numpy(np.asarray([f.pins for _,f,_ in batch],np.float16)).float()
        self.index=torch.from_numpy(addresses)
        self.columns=torch.from_numpy(vectors).float()

    @torch.inference_mode()
    def costs(self,policy):
        if policy in CONTROLS:
            c=self.columns
            base=self.inputs[:,0]*(160*col.COST)
            values=c[:,0]*(16*col.COST)
            if policy=='simple':
                # Only the pin assignment order matters. Favor direct
                # aliases, few Shannon cofactors and low decoder support.
                values=3.*c[:,2]+1.4*c[:,12]+.08*c[:,9]+.002*c[:,10]
        else:
            base,h=policy.context(self.inputs,self.pins)
            parts=[]
            for idx,v in zip(self.index.split(2048),self.columns.split(2048),strict=True):
                parts.append(policy.response(h[idx[:,0],idx[:,1]],v))
            values=torch.cat(parts)
        check(torch.isfinite(base).all() and torch.isfinite(values).all(),'invalid column score')
        integer=(values.double()*SCALE).round().long().tolist()
        bias=(base.double()*SCALE).round().long().tolist()
        start=0
        results=[]
        for k,(_,_,options) in enumerate(self.batch):
            table=[]
            for vals in options:
                end=start+len(vals)
                table.append(dict(zip(vals,integer[start:end],strict=True)))
                start=end
            results.append((table,bias[k]))
        check(start==len(integer),'column ranges')
        return results


def nearest(rows,old):
    return tuple(min(rb.addresses(r),key=lambda q:((q^w).bit_count(),q)) for
                 r,w in zip(rows,old,strict=True))


def decode(p,w,policies,stats,limit=DEFAULT_LIMIT,strict=True):
    """Return a complete table per gate, independently for each policy."""
    start=cpu()
    original=rb.controls(p)
    eligible=list(rb.edits(p,w,strict=strict))
    frames=[col.program(p,e) for e in eligible]
    solutions={key:[] for key in policies}
    stats['setup']+=cpu()-start
    stats['edits']+=len(eligible)
    stats['variants']+=sum(e.variants() for e in eligible)
    stats['nondeterministic']+=sum(e.variants()>1 for e in eligible)
    for chunk in grouped(frames):
        stamp=cpu()
        matrix=Matrix(chunk)
        stats['setup']+=cpu()-stamp
        stats['columns']+=len(matrix.columns)
        initial=[nearest(f.rows,original) for _,f,_ in chunk]
        for key,policy in policies.items():
            stamp=cpu()
            costs=matrix.costs(policy)
            stats[key+'_inference']+=cpu()-stamp
            stamp=cpu()
            for j,((idx,f,_),(table,bias)) in enumerate(zip(chunk,costs,strict=True)):
                e=eligible[idx]
                seed=initial[j]
                if policy=='nearest':
                    cols=assignment.columns(seed,len(table))
                    value=sum(t[x] for t,x in zip(table,cols,strict=True))
                    result=assignment.Result(seed,cols,value,sum(min(t.values()) for t in table),
                                             False,0,0,0,0)
                else:
                    result=assignment.solve(f.rows,table,seed,limit)
                    stats[key+'_exact']+=int(result.exact)
                    stats[key+'_states']+=result.states
                    stats[key+'_pruned']+=result.pruned
                check(idx==len(solutions[key]),'gate order')
                solutions[key].append((bias,result))
            stats[key+'_solve']+=cpu()-stamp
    check(all(len(a)==len(eligible) for a in solutions.values()),'coverage')
    return eligible,solutions


def fitted(folder,mode,seed,epochs,n,untrained=False):
    path=folder/(mode+'-'+str(seed))
    model=path/('initial.safetensors' if untrained else 'net.int8.safetensors')
    meta=json.loads((path/'training.json').read_bytes())
    h=sha(model.read_bytes())
    net,header=restore(model)
    cfg=header['config']
    check(cfg==meta['config'] and cfg['mode']==mode and cfg['seed']==seed and
          cfg['epochs']==epochs and cfg['source']['examples']==n and
          h==meta['files'][model.name] and header['epoch']==(0 if untrained else epochs),
          'different training run')
    if untrained:net=bytes_model(net)
    return net.eval(),dict(sha=h,config=cfg,untrained=untrained)


def emit(req,weights,limit=DEFAULT_LIMIT):
    """Inference API returning verified proposals, ordered by learned energy.

    The trained distribution consists of two independent operand pins.
    For a carry chain use closed_provider.proposals with the explicit
    carry-preservation constraint. No learned transfer is assumed there.
    """
    check(not req.carry and len(req.program.gates)<=10,'outside trained cell family')
    net,meta=restore(Path(weights))
    check(meta['format']=='int8' and meta['epoch']>0 and
          meta['config']['mode']=='energy','trained decoder required')
    stats=Counter()
    edits,all_results=decode(req.problem,req.program,{'network':net},stats,limit)
    seen={(req.words,req.program)}
    proposed=[]
    for e,(bias,r) in zip(edits,all_results['network'],strict=True):
        if not r.exact:continue
        tag=(r.words,e.program)
        if tag in seen:continue
        seen.add(tag)
        z=api.Proposal(req.identity,e.program,r.words,e.gate,e.term,e.stale,'energy')
        api.verify(req,z)
        proposed.append(((bias+r.value)/SCALE,z))
    return sorted(proposed,key=lambda entry:entry[0]),dict(stats)
