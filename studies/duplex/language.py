"""An executable prefix language for an entire programmable bit cell.

Generate the next-state output before the result. A gate allocates a
node after its last operand. Subsequent uses may reference it with
either phase. A programming pin is allocated on first use. Thus the
sequence itself determines the number of programming signals, the
logic, its data sharing and the control cone for each output.
"""
from capabilities import (Path,np,sha,raw,json,require,read,restore,unpack,pack,assignments,
          training,Program,truth,Spectrum,Instantiated,validate,torch,cpu,Counter,
          argparse,challenge,CELLS,PIN_LIMIT,code as base)
from twoport import FIXED,AND,XOR,MUX,FEES,Trace
from mix import programs
from functools import lru_cache
from itertools import product
import io
import math
import gzip
import resource

BLOCK=8
PIN=14
WIRE=PIN+1
NODE=WIRE+2*PIN_LIMIT
START=NODE+2*CELLS
END=START+1
NT=END+1
ARGS=(2,2,3)
STEPS=2+3*CELLS
META=8


def code():return sha(Path(__file__).read_bytes()+base().encode())


def stream(r):
    seen={}
    pins={}
    atoms=[]
    def send(lit):
        key=lit>>1
        inv=lit&1
        if key<FIXED:atoms.append(lit)
        elif key<FIXED+r.pins:
            if key not in pins:
                pins[key]=(len(pins),inv)
                atoms.append(PIN)
            else:
                slot,q=pins[key]
                atoms.append(WIRE+2*slot+(q^inv))
        elif key in seen:atoms.append(NODE+2*seen[key]+inv)
        else:
            gate=r.gates[key-FIXED-r.pins]
            atoms.append(BLOCK+2*gate[0]+inv)
            for v in gate[1:1+ARGS[gate[0]]]:send(v)
            seen[key]=len(seen)
    for y in reversed(r.roots):send(y)
    require(len(seen)<=CELLS and len(pins)<=PIN_LIMIT and len(atoms)<=STEPS,'program capacity')
    return bytes(atoms),tuple((i-FIXED,t) for i,(_,t) in pins.items())


class Machine:
    __slots__=('stack','pins','gates','roots','spent','length')

    def __init__(self):
        self.stack=[]
        self.pins=0
        self.gates=[]
        self.roots=[]
        self.spent=0
        self.length=0

    @property
    def ready(self):return len(self.roots)==2

    def context(self):
        if self.stack:parent,args=self.stack[-1]
        else:parent,args=START,self.roots
        return (len(self.roots),parent,len(args),len(self.stack),self.pins,len(self.gates),
                self.spent,self.length)

    def step(self,t):
        require(not self.ready,'trailing opcode')
        self.length+=1
        if 0<=t<BLOCK:v=t
        elif BLOCK<=t<PIN:
            require(len(self.gates)+len(self.stack)<CELLS,'too many gates')
            self.stack.append((t,[]))
            self.spent+=FEES[(t-BLOCK)//2]
            return
        elif t==PIN:
            require(self.pins<PIN_LIMIT,'too many control pins')
            v=2*(FIXED+self.pins)
            self.pins+=1
        elif WIRE<=t<WIRE+2*self.pins:v=2*FIXED+t-WIRE
        elif NODE<=t<NODE+2*len(self.gates):v=2*(FIXED+PIN_LIMIT)+t-NODE
        else:raise ValueError('unbound node or invalid token')
        while self.stack:
            sym,args=self.stack[-1]
            op=(sym-BLOCK)//2
            args.append(v)
            if len(args)<ARGS[op]:return
            self.stack.pop()
            v=2*(FIXED+PIN_LIMIT+len(self.gates))+(sym&1)
            self.gates.append((op,*args,*([0] if op!=MUX else [])))
        self.roots.append(v)

    def finish(self):
        require(self.ready and not self.stack,'incomplete program')
        def move(v):
            if v<2*(FIXED+PIN_LIMIT):return v
            return v-2*(PIN_LIMIT-self.pins)
        seq=tuple((k,move(a),move(b),move(c)) for k,a,b,c in self.gates)
        return Program(self.pins,seq,tuple(map(move,reversed(self.roots))))


def decode(atoms):
    m=Machine()
    for t in atoms:m.step(t)
    return m.finish()


def remap(word,pins):return sum((((word>>j)&1)^inv)<<i for i,(j,inv) in enumerate(pins))


def alphabet():
    return (['0','1','A','~A','B','~B','S','~S','AND','NAND','XOR','XNOR','MUX','NMUX','PIN']
            +[f'{sign}p{j}' for j in range(PIN_LIMIT) for sign in ('','~')]
            +[f'{sign}g{j}' for j in range(CELLS) for sign in ('','~')]+['START','END'])


def outcome_set(key):
    """Invariant even to pin permutations, inversion and redundant controls."""
    return np.unique(truth(key)).astype('<u2').tobytes()


def normalize(key):
    r=unpack(key)
    atoms,pins=stream(r)
    q=decode(atoms)
    require(stream(q)[0]==atoms,'non-canonical token stream')
    a=pack(q)
    require(outcome_set(a)==outcome_set(key),'changed programming set')
    return atoms


def records(bank,book,src):
    spec,parents,keys=programs(bank,book,src)
    base=set(parents)
    vocab={}
    for k in keys:
        token=normalize(k)
        vocab[token]=int(k in base or vocab.get(token,0))
    rows=sorted(vocab)
    batch=spec.evaluate([pack(decode(r)) for r in rows])
    return rows,batch,spec,np.array([vocab[s] for s in rows],np.uint8)


def write(a):
    time0=cpu()
    atoms,batch,spec,initial=records(a.bank,a.book,a.src)
    n=len(atoms)
    x=np.full((n,STEPS+1),END,np.uint8)
    state=np.zeros((n,STEPS+1,META),np.uint8)
    kinds=set()
    family=np.zeros((n,32),np.uint8)
    for j,r in enumerate(atoms):
        m=Machine()
        x[j,:len(r)]=list(r)
        for i,t in enumerate(r):
            state[j,i]=m.context()
            m.step(t)
        state[j,len(r)]=m.context()
        q=m.finish()
        require(m.spent==batch.meta[j,0] and len(q.gates)==batch.meta[j,2],'fee mismatch')
        kind=outcome_set(pack(q))
        kinds.add(kind)
        family[j]=np.frombuffer(bytes.fromhex(sha(kind)),np.uint8)
        if j%4093==0:
            require(all(q.table(y)==(int(z)%256,int(z)//256)
                        for y,z in enumerate(truth(pack(q)))),'wrong function table')
    value=batch.masks[:,0]
    nt=len(spec.modes)
    require(nt<=64 and len(alphabet())==NT,'width')
    z=((value[:,None]>>np.arange(nt,dtype=np.uint64))&1).astype(np.uint8)
    meta=dict(source=code(),bank=sha(a.bank.read_bytes()),modes=spec.modes,
              tokens=alphabet(),programs=n,initial=int(initial.sum()),
              distinct_programmable_tables=len(kinds),profiles=len(set(value.tolist())),
              fee=[int(k) for k in FEES])
    print('corpus',n,'initial',meta['initial'],'distinct',meta['distinct_programmable_tables'],
          'profiles',meta['profiles'],'task lengths',sorted(Counter(z.sum(1).tolist()).items()),
          'mean program',round(float((x!=END).sum()/n),3),flush=True)
    tmp=a.out.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,x=x,state=state,z=z,fee=batch.meta,init=initial,family=family,
                           meta=np.frombuffer(raw(meta),np.uint8))
    tmp.replace(a.out)
    print('complete',sha(a.out.read_bytes()),round(cpu()-time0,3),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','bank','out'):p.add_argument(k,type=Path)
    write(p.parse_args())

