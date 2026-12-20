"""Second translation for a restricted, acyclic Verilog process.

A branch returns one driver per whole output. Assignments shadow prior
drivers. A join creates a wire of exactly the destination width, so a
context-dependent expression is never merged before its assignment.
A missing driver on any feasible or infeasible path stays missing until
unconditionally assigned. Identifiers in expressions can only be inputs.
"""
from pathlib import Path
import re

def require(ok):
    if not ok:raise ValueError('unsupported combinational control flow')

class Lower:
    def __init__(self,top,ports,sizes,tokens):
        self.names=set(ports)|{top}
        self.inputs={x for x,v in ports.items() if v==b'input'}
        self.outputs={x for x,v in ports.items() if v==b'output'}
        self.sizes=sizes;self.data=tokens;self.i=0
        self.lines=[];self.k=0
    def take(self,x):
        if self.i<len(self.data) and self.data[self.i]==x:
            self.i+=1
            return True
        return False
    def pop(self):
        require(self.i<len(self.data))
        self.i+=1
        return self.data[self.i-1]
    def expr(self,end):
        tokens=[];nest=[]
        pairs={b'(':b')',b'[':b']',b'{':b'}'}
        while nest or not self.take(end):
            t=self.pop()
            if t in pairs:nest.append(pairs[t])
            if t in pairs.values():require(nest and nest.pop()==t)
            require(len(nest)<64 and t not in (b'=',b';'))
            if re.match(rb'[A-Za-z_]',t):require(t in self.inputs)
            tokens.append(t)
        require(tokens and len(tokens)<=2048)
        return b' '.join(tokens)
    def wire(self,width,rhs):
        while True:
            self.k+=1;v=b'trace_tmp_%d'%self.k
            if v not in self.names:break
        require(self.k<=4096)
        self.lines.append(b'wire [%d:0] '%(width-1)+v+b'; assign '+v+b' = '+rhs+b';')
        return v
    def join(self,cond,yes,no):
        out={}
        # The intersection implements definite assignment. No implicit
        # hold, uninitialized value or unreachable condition is assumed.
        for x in sorted(yes.keys()&no.keys()):
            a,b=yes[x],no[x]
            out[x]=a if a==b else self.wire(self.sizes[x],cond+b' ? '+a+b' : '+b)
        return out
    def statement(self,env,depth=0):
        require(depth<48)
        if self.take(b'begin'):
            while not self.take(b'end'):env=self.statement(env,depth+1)
            return env
        if self.take(b'if'):
            require(self.take(b'('))
            c=self.wire(1,b'|('+self.expr(b')')+b')')
            yes=self.statement(env,depth+1)
            no=self.statement(env,depth+1) if self.take(b'else') else env
            return self.join(c,yes,no)
        if self.take(b'case'):
            require(self.take(b'('))
            sel=self.expr(b')')
            cases=[];base=None
            while not self.take(b'endcase'):
                if self.take(b'default'):
                    require(base is None)
                    self.take(b':')
                    base=self.statement(env,depth+1)
                    continue
                labels=[]
                while True:
                    literal=self.pop()
                    require(literal[:1].isdigit())
                    labels.append(b'(('+sel+b') == ('+literal+b'))')
                    if not self.take(b','):break
                require(self.take(b':'))
                c=self.wire(1,b' || '.join(labels))
                cases.append((c,self.statement(env,depth+1)))
            require(cases)
            out=env if base is None else base
            for cond,active in reversed(cases):out=self.join(cond,active,out)
            return out
        if self.take(b';'):return env
        port=self.pop()
        require(port in self.outputs and self.take(b'='))
        value=self.wire(self.sizes[port],self.expr(b';'))
        return {**env,port:value}

def lower(header,ports,sizes,tokens):
    compiler=Lower(header[1],ports,sizes,tokens)
    values=compiler.statement({})
    require(compiler.i==len(tokens) and values.keys()==compiler.outputs)
    declarations=re.sub(rb'\boutput\s+reg\b',b'output wire',header[2])
    body=[b'module '+header[1]+b'('+declarations+b');',*compiler.lines]
    for name,v in sorted(values.items()):body.append(b'assign '+name+b' = '+v+b';')
    text=b'\n'.join(body)+b'\nendmodule\n'
    require(len(text)<=1_000_000)
    return text

def prove(d,top,alternative,interface):
    from audit import all_defined,frontend,run,digest,cpu
    t=cpu()
    (d/'drivers.v').write_bytes(alternative)
    if frontend(d,'drivers',top)!=interface:raise ValueError('procedural translation interface')
    all_defined(d,'drivers',top,interface)
    proof=run(d,'driversat',['yosys','-s','driversat.ys'],f'''read_verilog -noautowire spec.v
hierarchy -check -top {top}
proc
check -assert
rename {top} src
read_verilog -noautowire drivers.v
rename {top} explicit
miter -equiv -flatten src explicit paired
prep -top paired
check -assert
sat -enable_undef -set-def-inputs -verify -prove trigger 0
''')
    if 'Warning:' in proof or proof.count('SAT proof finished - no model found: SUCCESS!')!=1:
        raise ValueError('unverified combinational process')
    return dict(explicit=digest(alternative),cpu=round(cpu()-t,5),sat=True,defined=True)
