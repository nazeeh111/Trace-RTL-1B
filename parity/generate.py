"""Construct an XOR straight-line program from joint fanout masks."""
from learn import *
from functools import reduce,lru_cache
from operator import xor
import ctypes as ct, heapq, re

ROOT=Path(__file__).resolve().parent
@lru_cache(None)
def model(name):
    with np.load(ROOT/'models'/(name+'-q8.npz'),allow_pickle=False) as f:
        p=[f[f'q{j}']*f[f's{j}'] for j in range((len(f.files)-2)//2)]
        return f['mu'],f['std'],p

@lru_cache(None)
def library():
    lib=ct.CDLL(str(ROOT/'features.so'))
    lib.matrix.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    return lib

def actions(s,m):
    a=np.asarray(s,dtype='i')
    k=len(a)*(len(a)-1)//2
    out=np.empty((k,32),'f');ij=np.empty((k,2),'i')
    n=library().matrix(a.ctypes.data,len(a),m,out.ctypes.data,ij.ctypes.data)
    return out[:n],ij[:n]

def parse(text):
    name=re.search(r'module (\w+)\s*\(',text)[1]
    n=int(re.search(r'input\s+\[(\d+):0\]',text)[1])+1
    length=int(re.search(r'output logic\s+\[(\d+):0\]',text)[1])+1
    masks=[int(x,16) for x in re.findall(r"data_i & \d+'h([A-Fa-f0-9]+)",text)]
    if '^data_o[' in text:masks.append(reduce(xor,masks,(1<<n)-1))
    if not 1<=n<=256 or not 1<=len(masks)==length-n<=16 or min(masks)<=0:
        raise ValueError('unsupported source')
    return name,n,masks

def generate(text,mode,trial=0):
    if mode.startswith('sample'):
        return min((generate(text,'full-11',i) for i in range(int(mode[6:]))),key=lambda item:(item[1]['gates'],item[1]['depth']))
    name,n,masks=parse(text)
    rng=np.random.default_rng(trial)
    m=len(masks)
    wires=[f'data_i[{i}]' for i in range(n)]
    depth=[0]*n
    uses=[sum(((mask>>i)&1)<<j for j,mask in enumerate(masks)) for i in range(n)]
    gates=[];log=[]
    def add(u,v):
        k=len(wires)
        wires.append(f't{k}')
        gates.append(f'  assign t{k} = {wires[u]} ^ {wires[v]};')
        depth.append(1+max(depth[u],depth[v]))
        return k
    if mode=='agent':
        from coding_baseline import network
        pairs,outputs=network(n,masks)
        for i,j in pairs:add(i,j)
        outputs=[f'  data_o[{n+j}] = {wires[k]};' for j,k in enumerate(outputs)]
    else:
        if mode.startswith('restart'):
            buf=np.zeros((n*m,2),'i');a=np.array(uses,'i')
            fn=library().restarts
            fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p]
            count=fn(a.ctypes.data,n,int(mode[7:]),buf.ctypes.data)
            for i,j in buf[:count]:
                c=uses[i]&uses[j];uses[i]^=c;uses[j]^=c;add(i,j);uses.append(c)
        while not mode.startswith('restart'):
            active=[i for i,a in enumerate(uses) if a.bit_count()>1]
            x,pairs=actions([uses[i] for i in active],m)
            if len(x)==0:break
            if mode=='greedy': score=x[:,0].copy()
            elif mode=='teacher':
                fn=library().rollout_choice
                fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int]
                a=np.array([uses[i] for i in active],dtype='i')
                ix=fn(a.ctypes.data,len(a),708+len(log))
                if not 0<=ix<len(x):raise ValueError('rollout failed')
                score=np.zeros(len(x));score[ix]=1
            elif mode=='random': score=rng.random(len(x))
            elif mode=='contain': score=x[:,0]*10-x[:,1]-x[:,2]
            else:
                mu,std,p=model("full-11" if mode=="arrival" else mode)
                score=forward(p,(encode(x[:,:len(mu)])-mu)/std)[-1].ravel()
            if mode=='arrival':
                levels=np.asarray([depth[k] for k in active],dtype='f')
                score-=.05*levels[pairs].max(1)
            if trial:score=score+rng.gumbel(size=len(x))*(.12 if mode=='greedy' else .28)
            choice=int(score.argmax())
            i,j=[active[k] for k in pairs[choice]]
            c=uses[i]&uses[j]
            log.append([i,j,c,c.bit_count(),int(x[:,0].max())])
            uses[i]^=c;uses[j]^=c
            add(i,j);uses.append(c)
        outputs=[]
        for j in range(m):
            q=[(depth[i],i) for i,b in enumerate(uses) if (b>>j)&1]
            heapq.heapify(q)
            while len(q)>1:
                k=add(heapq.heappop(q)[1],heapq.heappop(q)[1])
                heapq.heappush(q,(depth[k],k))
            outputs.append(f'  data_o[{n+j}] = {wires[q[0][1]]};')
    header=text[:text.index('  always_comb')]
    body=[header,'  wire '+', '.join(wires[n:])+';',*gates,'  always_comb begin : p_encode',f'    data_o[{n-1}:0] = data_i;',*outputs,'  end',f'endmodule : {name}','']
    return '\n'.join(body),dict(gates=len(gates),depth=max(depth),trace=log)

if __name__=='__main__':
    for f in sorted(Path(sys.argv[1]).glob('*.sv')):
        print(f.stem,*[generate(f.read_text(),name)[1]['gates'] for name in ['greedy','contain','local-11','linear-11','full-11','full-23','full-37']],flush=True)
