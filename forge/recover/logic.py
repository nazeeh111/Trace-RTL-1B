"""Binary combinational DAG. Literal +1 denotes false; negation flips the sign."""
from pathlib import Path
from collections import defaultdict,Counter
import json,random,re,subprocess
from pysat.solvers import Solver

UNITS={'and':10,'xor':17,'mux':21}
def lit(a,j,mask):
    return a[j] if j>0 else mask^a[-j]
def pos(a,j):
    return a[j] if j>0 else -a[-j]

def expr(op,args):
    if op=='and':return args[0]&args[1]
    if op=='xor':return args[0]^args[1]
    if op=='mux':return (args[0]&~args[2])|(args[1]&args[2])
    raise ValueError(op)
def truth(op,args,out):
    a,b=args[:2]
    if op=='and':return [[a,-out],[b,-out],[-a,-b,out]]
    if op=='xor':return [[a,b,-out],[-a,-b,-out],[-a,b,out],[a,-b,out]]
    if op=='mux':
        sel=args[2]
        return [[sel,a,-out],[sel,-a,out],[-sel,b,-out],[-sel,-b,out],[a,b,-out],[-a,-b,out]]
    raise ValueError(op)

class Logic:
    def __init__(self,top,ports):
        self.top=top
        self.ports=ports
        self.inputs=[];self.names={1:"1'b0"};self.outputs=[]
        for k,p in ports.items():
            if not re.fullmatch(r'[a-zA-Z_]\w*',k) or k.startswith('trace_g'):raise ValueError('unsupported port')
            if p['direction'] not in ('input','output') or p.get('upto') or p.get('offset'):raise ValueError('unsupported interface')
            for i,b in enumerate(p['bits']):
                name=k+(f'[{i}]' if len(p['bits'])>1 else '')
                if p['direction']=='output':self.outputs.append((name,b));continue
                key=len(self.inputs)+2
                self.names[key]=name;self.inputs.append(b)
        self.first=len(self.inputs)+2
        self.nodes={};self.cache={}
        self.level={j:0 for j in range(1,self.first)}
        self.support={1:0,**{i:1<<(i-2) for i in range(2,self.first)}}
        self.targets=[]
    def make(self,k,*args):
        a,b=args[:2];s=1
        if k=='and':
            if a==1 or b==1 or a==-b:return 1
            if a==-1 or a==b:return b
            if b==-1:return a
            args=tuple(sorted((a,b)))
        elif k=='xor':
            if a<0:s=-s
            if b<0:s=-s
            a,b=abs(a),abs(b)
            if a==b:return s
            if min(a,b)==1:return s*max(a,b)
            args=tuple(sorted((a,b)))
        elif k=='mux':
            c=args[2]
            if c<0:c,a,b=-c,b,a
            if c==1 or a==b:return a
            if a==1 or a==c:return self.make('and',b,c)
            if b==1 or b==-c:return self.make('and',a,-c)
            if a==-1 or a==-c:return -self.make('and',-b,c)
            if b==-1 or b==c:return -self.make('and',-a,-c)
            if a==-b:return self.make('xor',a,c)
            if a<0:s,a,b=-1,-a,-b
            args=(a,b,c)
        else:raise ValueError(k)
        tag=(k,args)
        if tag not in self.cache:
            t=self.first+len(self.nodes)
            self.nodes[t]=tag;self.cache[tag]=t
            self.level[t]=1+max(self.level[abs(j)] for j in args)
            bits=0
            for j in args:bits|=self.support[abs(j)]
            self.support[t]=bits
        return s*self.cache[tag]

    @classmethod
    def read(cls,path,top):
        mod=json.loads(Path(path).read_text())['modules'][top]
        g=cls(top,mod['ports'])
        c=mod['cells']
        idx={}
        for cell in c.values():
            nets=cell['connections']
            if any(len(port)!=1 for port in nets.values()) or 'Y' not in nets:raise ValueError('not binary primitives')
            op=cell['type']
            if not re.fullmatch(r'\$_(NOT|AND|OR|XOR|MUX|XNOR|NOR|NAND)_',op):raise ValueError('unsupported cell '+op)
            idx[nets['Y'][0]]=op[2:-1],[nets[k][0] for k in sorted(nets) if k!='Y']
        seen={b:i+2 for i,b in enumerate(g.inputs)}
        seen.update({'0':1,'1':-1})
        def visit(b):
            if b in seen:return seen[b]
            op,deps=idx[b];x=list(map(visit,deps))
            if op=='NOT':y=-x[0]
            elif op in ('OR','NOR'):y=-g.make('and',-x[0],-x[1])
            else:y=g.make('and' if op=='NAND' else 'xor' if op=='XNOR' else op.lower(),*x)
            seen[b]=-y if op in ('NOR','NAND','XNOR') else y
            return seen[b]
        g.targets=[visit(b) for _,b in g.outputs]
        return g
    def live(self):
        queue=[abs(j) for j in self.targets]
        used=set()
        while queue:
            v=queue.pop()
            if v not in self.nodes or v in used:continue
            used.add(v)
            queue.extend(abs(j) for j in self.nodes[v][1])
        return sorted(used)
    def cost(self):
        return sum(UNITS[self.nodes[t][0]] for t in self.live())
    def rewrite(self,changes):
        # Rebuild by substitution, checking each dependency recursively.
        dst=Logic(self.top,self.ports)
        seen={i:i for i in range(1,self.first)}
        def visit(t):
            if t<0:return -visit(-t)
            if t in seen:return seen[t]
            if t in changes:
                val=visit(changes[t])
            else:
                k,args=self.nodes[t]
                val=dst.make(k,*[visit(j) for j in args])
            seen[t]=val
            return val
        dst.targets=[visit(j) for j in self.targets]
        return dst
    def emit(self):
        names=self.names.copy()
        code=[f"module {self.top}("+', '.join(self.ports)+');']
        for k,p in self.ports.items():
            n=len(p['bits'])
            ty=p['direction']+(' signed' if p.get('signed') else '')
            code.append(f'  {ty} '+(f'[{n-1}:0] ' if n>1 else '')+k+';')
        def wire(j):
            return ('~' if j<0 else '')+names[abs(j)]
        for t in self.live():
            k,xs=self.nodes[t]
            vals=list(map(wire,xs))
            a,b=vals[:2]
            rhs=f'{vals[2]} ? {b} : {a}' if k=='mux' else f'{a} & {b}' if k=='and' else f'{a} ^ {b}'
            names[t]='trace_g'+str(t)
            code.append(f'  wire {names[t]} = {rhs};')
        for (name,_),j in zip(self.outputs,self.targets):code.append(f'  assign {name} = {wire(j)};')
        return '\n'.join(code+['endmodule',''])

class Oracle:
    def __init__(self,g):
        self.g=g;self.s=Solver(name='g4')
        self.s.add_clause([-1])
        self.next=g.first
        self.queries=self.unknown=0
        self.sync()
    def sync(self):
        while self.next<self.g.first+len(self.g.nodes):
            i=self.next;self.next+=1
            for clause in truth(*self.g.nodes[i],i):self.s.add_clause(clause)
    def witness(self,pins):
        self.sync()
        self.queries+=1
        self.s.conf_budget(5000)
        result=self.s.solve_limited(assumptions=pins)
        if result is None:self.unknown+=1;return None
        if not result:return False
        vals={j for j in self.s.get_model() if j>1 and j<self.g.first}
        return tuple(int(j in vals) for j in range(2,self.g.first))
    def equivalent(self,a,b):
        if a==b:return False
        v=self.witness([a,-b])
        return self.witness([-a,b]) if v is False else v
    def close(self):
        self.s.delete()

def simulate(g,cols,m):
    a={1:0,**{i:x for i,x in enumerate(cols,2)}}
    for j,(op,args) in g.nodes.items():a[j]=expr(op,[lit(a,i,m) for i in args])
    return a

def patterns(g,oracle,seed=31,samples=384,extra=192):
    r=random.Random(seed)
    cols=[]
    for i in range(len(g.inputs)):
        base=r.getrandbits(samples-2)<<2|1
        cols.append(base)
    limit=min(len(cols),128)
    for i in range(limit):
        cols[i]|=1<<(samples+i)
    samples+=limit
    data=simulate(g,cols,(1<<samples)-1)
    rare=[(i,x) for i,x in data.items() if i in g.nodes and min(x.bit_count(),samples-x.bit_count())<2]
    r.shuffle(rare)
    found=0
    for i,x in rare[:extra]:
        w=oracle.witness([-i if x.bit_count()>2 else i])
        if not w:continue
        for j,v in enumerate(w):cols[j]|=v<<samples
        samples+=1;found+=1
    return cols,samples,found

def compile_graph(path,top,d):
    if not re.fullmatch(r'[A-Za-z_]\w*',top):raise ValueError('top')
    (d/'input.v').write_bytes(path.read_bytes())
    p=subprocess.run(['yosys','-q','-p',f'read_verilog input.v; synth -top {top} -noabc; check -assert; write_json bits.json'],cwd=d,
                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
    if p.returncode:raise ValueError('parse error')
    return Logic.read(d/'bits.json',top)
