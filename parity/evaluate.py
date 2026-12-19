"""Exact all-input checking for the XOR/NOT fragment of Yosys RTLIL, including mapped cells."""
from generate import *
import tempfile,subprocess,hashlib,shutil,concurrent.futures
sys.path.insert(0,str(ROOT.parent))
from flow import setup,run,digest

def prove(path,top,n,masks):
    mod=json.loads(path.read_text())['modules'][top]
    pins=mod['ports']
    if list(pins)!=['data_i','data_o'] or [v['direction'] for v in pins.values()]!=['input','output'] or any(set(v)-{'direction','bits'} for v in pins.values()):
        raise ValueError('port mismatch')
    ins=pins['data_i']['bits']
    if len(ins)!=n or len(set(ins))!=n or not all(type(v)==int for v in ins):
        raise ValueError('input mismatch')
    known={v:1<<j for j,v in enumerate(ins)}
    known.update({'0':0,'1':1<<n})
    pending=list(mod['cells'].values())
    while pending:
        remain=[]
        for cell in pending:
            c=cell['connections'];k=cell['type']
            if k not in ('$_XOR_','$_NOT_','$_XNOR_') or any(len(v)!=1 for v in c.values()):
                raise ValueError('outside affine fragment: '+k)
            deps=[c['A'][0]]+([] if k=='$_NOT_' else [c['B'][0]])
            if not all(x in known for x in deps):
                remain.append(cell);continue
            y=c['Y'][0]
            if y in known or type(y)!=int:raise ValueError('driver conflict')
            known[y]=reduce(xor,(known[x] for x in deps),0 if k=='$_XOR_' else 1<<n)
        if len(pending)==len(remain):raise ValueError('cycle or undefined input')
        pending=remain
    forms=[known[b] for b in pins['data_o']['bits']]
    if forms!=[1<<j for j in range(n)]+masks:raise ValueError('affine proof mismatch')
    return [hex(x) for x in forms]

def measure(d,source,contract):
    top,n,masks=contract
    d.mkdir()
    for fn in ['cells.lib','tech.lef','macro.lef']:os.link(d.parent/fn,d/fn)
    (d/'gold.v').write_text(source)
    y=run(d,'map',['yosys','-s','map.ys'],(ROOT/'map.ys').read_text().replace('TOP',top))
    if 'Area for cell type' in y:raise ValueError('incomplete area')
    area=float(re.findall(r"Chip area for module .*?: ([\d.]+)",y)[-1])
    proof={i:prove(d/(i+'.json'),top,n,masks) for i in ['before','after']}
    (d/'proof.json').write_text(json.dumps(proof))
    s=run(d,'sta',['openroad','-no_init','-threads','1','-exit','sta.tcl'],(ROOT/'sta.tcl').read_text().replace('TOP',top))
    if 'Warning' in s or 'Error' in s or 'slack (MET)' not in s:raise ValueError('timing unverified')
    slack=float(re.findall(r'worst slack(?: max)?\s+(-?[\d.]+)',s)[-1])
    if not (0<area<1e8 and 0<=slack<=2):raise ValueError('bad metrics')
    return dict(area=area,slack_ns=slack,proof=digest(json.dumps(proof).encode()),sha=digest(source.encode()))

def simulate(d,text,gate,contract):
    top,n,ms=contract
    (d/'source.sv').write_text(text)
    (d/'candidate.sv').write_text(gate.replace(top,'candidate'))
    rng=np.random.default_rng(92)
    patterns=[0]+[1<<i for i in range(n)]+[int.from_bytes(rng.bytes((n+7)//8),'little')%(1<<n) for _ in range(256)]
    tb=f'module tb; reg [{n-1}:0] x; wire [{n+len(ms)-1}:0] a,b; {top} u(x,a); candidate v(x,b); initial begin\n'
    for v in patterns:tb+=f"x={n}'h{v:x}; #1; if ((^a===1'bx) || a!==b) $fatal(1);\n"
    (d/'tb.sv').write_text(tb+'$display("PASS");end endmodule\n')
    run(d,'compile',['iverilog','-g2012','-s','tb','-o','sim','source.sv','candidate.sv','tb.sv'])
    if 'PASS' not in run(d,'simulation',['vvp','sim']):raise ValueError('simulation failed')
    return len(patterns)

def assess(d,text,methods):
    t=time.monotonic()
    contract=parse(text)
    setup(d)
    ref=measure(d/'original',text,contract)
    result={'original':ref}
    for method in methods:
        try:
            tick=time.monotonic()
            gate,meta=generate(text,method)
            gen=time.monotonic()-tick
            r=measure(d/method,gate,contract)
            num=simulate(d/method,text,gate,contract)
            result[method]=dict(**r,gates=meta['gates'],depth=meta['depth'],vectors=num,gen_s=gen,
                gain=max(0.,1-r['area']/ref['area']))
        except Exception as e:result[method]=dict(error=str(e),gain=0)
    result['seconds']=time.monotonic()-t
    return result

def job(f):
    dest=out/(f.stem+'.json')
    if dest.exists():return
    with tempfile.TemporaryDirectory() as tmp:
        try:res=assess(Path(tmp)/'trial',f.read_text(),methods)
        except Exception as e:res=dict(error=str(e))
        print(f.stem,{k:v.get('error',v.get('area')) for k,v in res.items() if isinstance(v,dict)} or res,flush=True)
        dest.with_suffix('.tmp').write_text(json.dumps(res,indent=2))
        dest.with_suffix('.tmp').replace(dest)
if __name__=='__main__':
    methods=sys.argv[3:] or ['greedy','contain','full-11','full-23','full-37','local-11','linear-11']
    out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
    start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(job,sorted(Path(sys.argv[1]).glob('*.sv'))))
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    print('wall',time.monotonic()-start,'child CPU',r.ru_utime+r.ru_stime,'peak child KiB',r.ru_maxrss)
