"""Train on procedurally generated circuits with whole-cover feedback."""
import sys, subprocess, tempfile, time, json
from graph import *

def dataset():
    rng=np.random.default_rng(445)
    ops=['a+b','a-b','a^b^c','(a&b)|(b&c)|(c&a)','a<<b[2:0]','a>b?b:c','a & ~b | b & c','(a^b)+(a&c)','a*b','(a-1)&a','(a&b)==c?a:b','c[0]?a:b']
    with tempfile.TemporaryDirectory() as d:
        for i in range(42):
            width=int(rng.integers(5,16))
            ex=rng.choice(ops,size=4,replace=False)
            rtl=f"""module top(input [{width-1}:0] a,b,c,input [3:0] s,output [{width-1}:0] y,z);
wire [{width-1}:0] u=s[0]?({ex[0]}):({ex[1]}),v=s[1]?({ex[2]}):({ex[3]});
assign y=s[2]?u:v; assign z=s[3]?u&c:v^b;
endmodule"""
            Path(d,'x.v').write_text(rtl)
            subprocess.run(['yosys','-q','-p','read_verilog x.v; synth -top top -noabc; aigmap; clean; write_aiger -ascii x.aag'],cwd=d,check=True)
            yield Graph(Path(d,'x.aag'))

def train(dest,seed):
    rng=np.random.default_rng(seed)
    graphs=list(dataset())
    norms=[g.solve(np.zeros(132),2)[0] for g in graphs]
    def loss(x,ids):
        return np.mean([graphs[i].solve(x,2)[0]/norms[i] for i in ids])
    center=rng.normal(0,.14,132);center[120:]=0
    best=1.;path=Path(dest)
    history=[]
    sigma=np.full(132,.085)
    for step in range(100):
        ids=rng.choice(32,8,replace=False)
        xs=center+sigma*rng.normal(size=(32,132))
        scores=[loss(x,ids) for x in xs]
        elite=xs[np.argsort(scores)[:6]]
        center=.3*center+.7*elite.mean(0)
        sigma=np.maximum(.019,.85*sigma+.15*elite.std(0))
        val=loss(center,range(32,42))
        history.append([step,float(np.mean(scores)),float(val)])
        if val<best:
            best=val
            path.write_text(json.dumps(dict(seed=seed,step=step,weights=center.tolist(),validation=val))+'\n')
        if step%5==0:print(step,val,best,flush=True)
    path.with_suffix('.log.json').write_text(json.dumps(history)+'\n')
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]))
