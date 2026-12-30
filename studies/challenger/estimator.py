"""An independent prediction of standard-cell cover area and critical timing.

Decode the supplied, pinned Nangate45 library. The estimator never
calls a synthesis or timing tool. It ignores placement and uses a
restricted four-input, unit-strength cover with no logic rewriting.
Results are approximate features for search, never STA evidence.
"""
from pathlib import Path
from functools import lru_cache
import hashlib, ctypes as C, os, ast, re
import numpy as np

HERE=Path(__file__).resolve().parent
LIB_HASH='8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1'
NAMES=('AND2','AND3','AND4','AOI21','AOI22','AOI211','INV','MUX2','NAND2','NAND3',
       'NAND4','NOR2','NOR3','NOR4','OAI21','OAI22','OAI211','OR2','OR3','OR4','XNOR2','XOR2')
FIELD=20
STRIDE=12
DIM=FIELD+len(NAMES)*STRIDE


def code():
    return hashlib.sha256(Path(__file__).read_bytes()+(HERE/'approx.cpp').read_bytes()+LIB_HASH.encode()).hexdigest()


def ensure(q,why):
    if not q:raise ValueError(why)


def truth(expression,pins):
    # Parse only the Boolean subset actually used by this library.
    root=ast.parse(expression.replace('!','~'),mode='eval').body
    n=len(pins)
    def evaluate(e,j):
        if isinstance(e,ast.Name):return j>>pins.index(e.id)&1
        if isinstance(e,ast.UnaryOp) and isinstance(e.op,ast.Invert):return evaluate(e.operand,j)^1
        if isinstance(e,ast.BinOp):
            a,b=evaluate(e.left,j),evaluate(e.right,j)
            if isinstance(e.op,ast.BitAnd):return a&b
            if isinstance(e.op,ast.BitOr):return a|b
            if isinstance(e.op,ast.BitXor):return a^b
        raise ValueError('unknown operation')
    return sum(evaluate(root,j)<<j for j in range(1<<n))


def value(body,name,number=False):
    text=re.search(r'(?m)^\s*'+name+r'\s*:\s*([^;]+);',body)
    ensure(text,'missing '+name)
    v=text.group(1).strip().strip('"')
    return float(v) if number else v


def chart(text,name):
    raw=re.search(r'\b'+name+r'\s*\([^)]*\)\s*\{([^}]+)\}',text).group(1)
    rows=re.findall(r'"([^"]*)"',raw)
    data=np.asarray([list(map(float,row.split(','))) for row in rows],np.float32)
    ensure(data.shape==(9,7) and (np.diff(data[:2],axis=1)>0).all(),'unexpected chart')
    return data


def decode_cell(body):
    info=np.zeros(7,np.float32)
    info[2]=value(body,'area',True)
    terms=re.split(r'\n\s+pin \((\w+)\)\s+\{',body)[1:]
    ports=dict(zip(terms[::2],terms[1::2],strict=True))
    inputs=[key for key,chunk in ports.items() if value(chunk,'direction')=='input']
    output,=[chunk for chunk in ports.values() if value(chunk,'direction')=='output']
    info[0]=len(inputs)
    info[1]=truth(value(output,'function'),inputs)
    for j,pin in enumerate(inputs):info[3+j]=value(ports[pin],'capacitance',True)
    data=np.zeros((4,2,2,16,7),np.float32)
    for entry in re.split(r'\btiming \(\) \{',output)[1:]:
        j=inputs.index(value(entry,'related_pin'))
        negative={'positive_unate':0,'negative_unate':1}[value(entry,'timing_sense')]
        for k,edge in enumerate(('fall','rise')):
            d=chart(entry,'cell_'+edge)
            tr=chart(entry,edge+'_transition')
            ensure(np.array_equal(d[:2],tr[:2]),'slew axes')
            prev=data[j,k^negative,k]
            y=np.vstack([d,tr[2:]])
            if prev[0,0]>0:
                ensure(np.array_equal(d[:2],prev[:2]),'delay axes')
                y=np.maximum(y,prev)
            prev[:]=y
    ensure((data[:len(inputs),:,:,0,0].max(1)>0).all(),'missing arc')
    return np.concatenate([info,data.ravel()])


@lru_cache(1)
def tables():
    src=Path(os.environ['LIB']).read_bytes()
    ensure(hashlib.sha256(src).hexdigest()==LIB_HASH,'cell library hash mismatch')
    cells=dict(re.findall(r'(?s)\n  cell \((\w+)_X1\) \{(.*?)\n  \}',src.decode()))
    return np.stack([decode_cell(cells[name]) for name in NAMES])


@lru_cache(1)
def kernel():
    tbl=tables()
    so=Path(os.environ.get('TRACE_APPROX',HERE/'_approx.so')).resolve()
    lib=C.CDLL(str(so))
    lib.configure.argtypes=[C.c_int,C.c_int,C.c_void_p]
    lib.configure.restype=lib.describe.restype=C.c_int
    lib.describe.argtypes=[C.c_int]*3+[C.c_void_p]*2+[C.c_int]+[C.c_void_p]*3
    ensure(lib.configure(*tbl.shape,tbl.ctypes.data)==DIM,'library load')
    return lib


def describe(g,beta=(.0,5.,120.),rounds=(3,3,1)):
    alpha=np.asarray(beta,dtype=np.float32)
    steps=np.asarray(rounds,dtype=np.int32)
    ensure(alpha.shape==steps.shape and alpha.ndim==1 and alpha.flags.c_contiguous
           and steps.flags.c_contiguous,'price shape')
    n=len(g.gates)
    lines=np.asarray(g.gates[g.n+1:],dtype=np.int32)
    out=np.asarray(g.out,dtype=np.int32)
    ensure(lines.shape==(n-g.n-1,2) and out.ndim==1 and out.flags.c_contiguous,'AIG shape')
    result=np.empty((len(alpha),DIM),np.float32)
    status=kernel().describe(n,g.n,len(out),lines.ctypes.data,out.ctypes.data,len(alpha),
                    alpha.ctypes.data,steps.ctypes.data,result.ctypes.data)
    ensure(status==0,'cover failure '+str(status))
    ensure(np.isfinite(result).all() and (result[:,:2]>0).all(),'invalid estimates')
    return result


def tests():
    from dual_word import Graph, require
    t=tables()
    for op,name,k in [('AND','AND2',2),('MUX','MUX2',3),('XOR','XOR2',2),('OR','OR2',2)]:
        g=Graph(k)
        g.out=[getattr(g,op)(*[2*i+2 for i in range(k)])]
        x=describe(g)
        require(x[0,FIELD+STRIDE*NAMES.index(name)]==1 and x[0,0]==t[NAMES.index(name),2],
            'one-cell check '+name)
        print(op,x[:,0:2].tolist())
    for n in (2,4,8,16,32,64):
        g=Graph(n+1)
        x=2
        for i in range(n):x=g.AND(x,4+2*i)
        g.out=[x]
        y=describe(g)
        require(np.isfinite(y).all(),'invalid estimates')
    print('ok',len(t),DIM,code())


if __name__=='__main__':tests()

