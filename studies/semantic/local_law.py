"""Extract a checkable relation and synthesize new terminals under it.

The student trained only on one-tap interventions. Query its local scores
at both values of an *unknown* Boolean expression. For a fixed site and
opcode setting, this gives a ternary function over the operand bits and
incoming state. It can constrain an expression of any depth.

The classification gets a separate exhaustive check. Even a certified
local relation cannot accept a circuit. Every emitted program is interpreted
again, bound, checked on whole words, and measured independently.
"""
from edge_net import (Path,np,torch,raw,digest,sha,boot,resource,require,pair,reverse_state,
                       goal,LUT,restore,pack,unpack,Effects,cpu,Counter,defaultdict,argparse)
from intervention import (Rule,orient,truth,switch,ALL,FIXED,taps,Program,lru_cache)
import edge_net
import json
from dataclasses import dataclass


def code():return sha(Path(__file__).read_bytes()+edge_net.code().encode())


def analytical():
    # Exhaust all combinations, including combinations that could be
    # unreachable in a particular family of fitted graphs.
    out=[]
    for y,n,dy,dn,old,new,ty,tn in LUT.tolist():
        change=old^new
        out.append((y^(dy&change))==ty and (n^(dn&change))==tn)
    return np.array(out,bool)


def evidence(scores):
    expected=analytical()
    require(scores.shape==(256,) and np.isfinite(scores).all(),'wrong local logits')
    got=scores>0
    return dict(cases=256,correct=int((got==expected).sum()),accept=int(got.sum()),
           bad_accept=int((got&~expected).sum()),bad_reject=int((~got&expected).sum()),
           lowest_true=float(scores[expected].min()),highest_false=float(scores[~expected].max()),
           signature=sha(got.tobytes()))


class Law:
    def __init__(self,file,strict=True):
        if file is None:
            self.version='symbolic'
            self.bits=analytical()
            self.proof=None
        else:
            model,self.info=restore(file)
            self.version=digest(file)
            with torch.inference_mode():logits=model().numpy()
            self.proof=evidence(logits)
            if strict:require(self.proof['correct']==256,'uncertified edit factor')
            self.bits=logits>0
        # Given the two observed values, their changes, and the old
        # wire, what *must* the unknown source do on this input row?
        v=np.arange(256,dtype=np.uint16)&223
        self.flex=self.bits[v].astype(np.uint8)+2*self.bits[v|32].astype(np.uint8)

    def recover(self,state,pairing):
        old=state.before
        diff=state.diff
        def observe(q):return LUT[q&255]|(LUT[q>>8]<<1)
        info=observe(old)[None,:,:]|(observe(diff)<<2)|(LUT[state.source]<<4)
        target=goal(pairing[0]+256*pairing[1])
        for phase,t in enumerate(target):
            v=self.flex[info|t]
            rows,words=np.nonzero(np.all(v!=0,axis=-1))
            selected=v[rows,words]
            care=np.packbits(selected!=3,axis=1,bitorder='little')[:,0]
            values=np.packbits(selected==2,axis=1,bitorder='little')[:,0]
            yield phase,rows,words,values,care


def checked(effects,op,model,compare=True):
    values=list(model.recover(effects,op))
    if compare:
        exact=list(effects.obligations(op))
        for a,b in zip(exact,values,strict=True):
            require(all(np.array_equal(x,y) for x,y in zip(a,b,strict=True)),
                    'inverse relation disagrees')
    return values


def run(a):
    boot()
    t=cpu()
    reports=[]
    for file in a.files:
        op=Law(file,False)
        r=dict(weight=op.version,mode=op.info['net']['mode'],quant=op.info['quant'],
               seed=op.info['plan']['seed'],proof=op.proof)
        reports.append(r)
        print(json.dumps(r,sort_keys=True),flush=True)
    if a.out:
        a.out.write_bytes(raw(dict(version=code(),expected=sha(analytical().tobytes()),reports=reports))+b'\n')
    print('cost',cpu()-t,resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('files',nargs='+',type=Path)
    p.add_argument('--out',type=Path)
    run(p.parse_args())

