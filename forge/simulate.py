"""Independent Icarus simulation of two source designs on deterministic input vectors."""
import re,random,time,resource,json,sys,hashlib
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from flow import run,digest
def vectors(interface,seed,random_count):
    widths=[x[2] for x in interface if x[1]=='input']
    n=sum(widths)
    if n<=12:return range(1<<n)
    if n>4096:raise ValueError('port bound')
    mask=(1<<n)-1
    r=random.Random(seed)
    corpus={0:None,mask:None}
    offset=0
    for width in widths:
        q=(1<<width)-1
        for i in range(width):
            for v in (1<<i,(1<<i)-1):
                corpus[v<<offset]=None
                corpus[mask^(v<<offset)]=None
        for x in [q,q//3,q//5,q//7,q//17]:
            corpus[x<<offset]=None;corpus[mask^(x<<offset)]=None
        offset+=width
    for v in range(random_count):
        if v%3:
            x=r.getrandbits(n)
        else:
            x=offset=0
            for w in widths:
                y=(1<<w)-1
                z=r.choice([0,1,y,y//2,(y+1)//2,r.getrandbits(w)])
                x|=z<<offset
                offset+=w
        corpus[x]=None
    # Some edge-biased draws coincide. Top up with distinct uniform inputs.
    while len(corpus)<min(1<<n,random_count):
        corpus[r.getrandbits(n)]=None
    return list(corpus)

def differential(d,top,interface,seed=67421,samples=4096):
    from procedural import translation
    drivers=translation((d/'spec.v').read_bytes())
    return _compare(d,top,interface,drivers==b'',seed,samples)

def _compare(d,top,interface,small_process,seed,samples):
    for base in ['spec','candidate']:
        raw=(d/(base+'.v')).read_bytes()
        # Locate the declaration outside comments and preserve directive text.
        from dialect import COMMENT
        view=COMMENT.sub(lambda m:b' '*len(m[0]),raw)
        matches=list(re.finditer(rb'\bmodule\s+('+re.escape(top.encode())+rb')\b',view))
        if len(matches)!=1:raise ValueError('simulation top')
        i,j=matches[0].span(1)
        (d/(base+'sim.v')).write_bytes(raw[:i]+b'sim_'+base.encode()+raw[j:])
    ni,no=[sum(x[2] for x in interface if x[1]==direction) for direction in ('input','output')]
    exhaustive=small_process or ni<=12
    if small_process and ni>16:raise ValueError('exhaustive simulation bound')
    cases=range(1<<ni) if exhaustive else vectors(interface,seed,samples)
    num=len(cases)
    text=''.join(f'{v:0{(ni+3)//4}x}\n' for v in cases)
    (d/'vectors.hex').write_text(text)
    tb=f'''module tb;
reg [{ni-1}:0] x;
reg [{ni-1}:0] bits [0:{num-1}];
wire [{no-1}:0] a,b;
integer i;
'''
    for mod,y in [('spec','a'),('candidate','b')]:
        args=[]
        idx={'input':0,'output':0}
        for port,way,width,*_ in interface:
            pos=idx[way];idx[way]+=width
            name='x' if way=='input' else y
            args.append(f'.{port}({name}[{pos+width-1}:{pos}])')
        tb+=f'sim_{mod} unit_{y}('+','.join(args)+');\n'
    tb+=f'''initial begin
  $readmemh("vectors.hex",bits);
  for(i=0;i<{num};i=i+1) begin
    x=bits[i]; #1;
    if ((^a === 1'bx) || (a !== b)) $fatal(1,"Mismatch x=%h spec=%h candidate=%h",x,a,b);
  end
  $display("PASS %d",i);
end
endmodule
'''
    (d/'tb.v').write_text(tb)
    log=run(d,'compile',['iverilog','-g2012','-s','tb','-o','sim','specsim.v','candidatesim.v','tb.v'])
    if 'warning' in log.lower():raise ValueError('Icarus warning')
    out=run(d,'simulate',['vvp','sim'])
    if not re.fullmatch(r'\s*PASS\s+'+str(num)+r'\s*',out):raise ValueError('incomplete simulation')
    return dict(count=num,digest=digest(text.encode()),seed=seed,exhaustive=exhaustive)

if __name__=='__main__':
    for path in sys.argv[1:]:
        d=Path(path)
        data=json.loads((d/'audit.json').read_text())
        if digest((d/'spec.v').read_bytes())!=data['spec'] or digest((d/'candidate.v').read_bytes())!=data['candidate']:
            raise ValueError('simulation files changed')
        r=differential(d,data['top'],data['interface'])
        (d/'simulation.json').write_text(json.dumps(r)+'\n')
        print(d.name,r,flush=True)
