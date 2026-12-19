from cuts import *

def train(seed,epochs=36,width=48,prefix=""):
    ds=np.load(prefix+'dataset.npz')
    data=ds['x']; x=data[:,1:]; y=np.log(data[:,:1])
    mu=x.mean(0);sd=x.std(0)+1e-6
    x=(x-mu)/sd
    r=np.random.default_rng(seed)
    p=[]
    for i,j in zip([x.shape[1],width,width//2],[width,width//2,1]):
        p.extend([r.normal(0,i**-.5,(i,j)),np.zeros(j)])
    m=[0]*len(p);v=[0]*len(p)
    t=0
    for epoch in range(epochs):
        for k in np.array_split(r.permutation(len(x)),max(1,len(x)//256)):
            a=x[k]; b=np.tanh(a@p[0]+p[1]);c=np.tanh(b@p[2]+p[3]);d=c@p[4]+p[5]
            g=(d-y[k])/len(k)
            h=(g@p[4].T)*(1-c*c)
            i=(h@p[2].T)*(1-b*b)
            t+=1
            for j,dj in enumerate([a.T@i,i.sum(0),b.T@h,h.sum(0),c.T@g,g.sum(0)]):
                m[j]=.9*m[j]+.1*dj;v[j]=.999*v[j]+.001*dj**2
                p[j]-=.0025*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
        if (epoch+1)%12==0:
            z=predict([mu,sd,*p],data[:,1:])
            print(seed,epoch+1,'fit MAE',abs(z-data[:,0]).mean(),flush=True)
            np.savez(f'{prefix}model-{seed}.npz',mu,sd,*p)
    return [mu,sd,*p]

def predict(model,x):
    if len(model)==3:
        mu,sd,w=model
        return np.exp(((x-mu)/sd)@w)
    mu,sd,a,b,c,d,e,f=model
    return np.exp((np.tanh(np.tanh((x-mu)/sd@a+b)@c+d)@e+f).ravel())

def load(seed,prefix=''):
    with np.load(f'{prefix}model-{seed}.npz') as m:return [m[k] for k in m.files]

class Graph:
    def __init__(self,t):
        self.t=t
        self.nodes={}
        self.vals=[0]+t.x[:]
    def val(self,s):
        return self.vals[s>>1]^(self.t.M if s&1 else 0)
    def And(self,a,b):
        if a==b or b==1:return a
        if a==1:return b
        if not a or not b or a==b^1:return 0
        edge=tuple(sorted((a,b)))
        if edge not in self.nodes:
            self.nodes[edge]=len(self.vals)<<1
            self.vals.append(self.val(a)&self.val(b))
        return self.nodes[edge]
    def Or(self,a,b):return self.And(a^1,b^1)^1
    def Xor(self,a,b):return self.Or(self.And(a,b^1),self.And(a^1,b))
    def build(self,op,i,a,b):
        x=2*i+2
        if op=='and':return self.And(x,a)
        if op=='nand_sel':return self.And(x^1,a)
        if op=='or_not_sel':return self.Or(x^1,a)
        if op=='or':return self.Or(x,a)
        if op=='xor':return self.Xor(x,a)
        if op=='mux':return self.Or(self.And(x^1,a),self.And(x,b))
        return self.Xor(a,self.And(x^(op=='ndav'),b))
    def verilog(self,roots):
        def name(a):
            i=a>>1
            return ('~' if a&1 else '')+("1'b0" if i==0 else f'x[{i-1}]' if i<=self.t.n else f'w{i}')
        lines=[f'module top(input [{self.t.n-1}:0] x,output [{len(roots)-1}:0] y);']
        lines.extend(f'wire {name(v)} = {name(a)} & {name(b)};' for (a,b),v in self.nodes.items())
        lines.extend(f'assign y[{i}] = {name(s)};' for i,s in enumerate(roots))
        return '\n'.join(lines+['endmodule',''])

def synth(t,roots,kind,model=None):
    g=Graph(t)
    memo={y:(2*i,0) for y,i in t.term.items()}
    cache={y:0 for y in t.term}
    count=0
    def rec(f):
        nonlocal count
        y=t.canon(f)
        if y not in memo:
            act=list(t.actions(y)); count+=len(act)
            unseen=sorted({t.canon(b) for a in act for b in a[1:3]}-cache.keys())
            if unseen:
                if kind=='oracle':scores=[t.label(b)[0] for b in unseen]
                else:
                    X=np.array([t.features(b) for b in unseen])
                    n=X[:,0]
                    if kind=='support':scores=n-1
                    elif kind=='influence':scores=(n-1)*np.maximum(1,X[:,9])
                    elif kind=='struct':scores=(n-1)*(1+(n-X[:,3])/2)
                    elif kind=='net':scores=predict(model,X)
                    else:raise KeyError(kind)
                cache.update(zip(unseen,scores))
            def key(opt):
                c,a,b,i,op=opt
                return c+cache[t.canon(a)]+cache[t.canon(b)]
            c,a,b,i,op=min(act,key=key)
            ga,ca=rec(a);gb,cb=rec(b)
            v=g.build(op,i,ga,gb)
            assert g.val(v)==y
            memo[y]=v,c+ca+cb
        v,c=memo[y]
        return v^(f&1),c
    out=[rec(z) for z in roots]
    assert all(g.val(v)==f for (v,c),f in zip(out,roots))
    return dict(aig=len(g.nodes),tree=sum(c for v,c in out),expanded=count,states=len(cache)-len(t.term)),g.verilog([v for v,c in out])

def evaluation():
    models={s:load(s) for s in (11,23,37)}
    rows=[]
    for n in (6,7,8):
        t=Truth(n)
        for name,f in held(n):
            row=dict(n=n,name=name,tt=hex(f))
            for kind in ['support','influence','struct',*models]:
                row[str(kind)]=synth(t,[f],'net' if kind in models else kind,models.get(kind))[0]
            row['opt_tree']=t.label(f)[0]
            rows.append(row)
    for n in (6,7,8,None):
        for kind in ['support','influence','struct','11','23','37']:
            s=[r for r in rows if not n or r['n']==n]
            print(n,kind,[sum(r[kind][m] for r in s) for m in ['aig','tree','expanded','states']],sum(r['opt_tree'] for r in s))
    return rows

if __name__=='__main__':
    st=time.monotonic()
    if '--train' in sys.argv:
        for seed in [11,23,37]:train(seed)
    tr=time.monotonic()
    rows=evaluation()
    stats=dict(rows=rows,cpu=time.process_time(),train_s=tr-st,eval_s=time.monotonic()-tr,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path('scores.json').write_text(json.dumps(stats,indent=2))
