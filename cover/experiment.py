"""Evaluate frozen covers on the pinned challenge, retaining original on failure."""
from graph import *
from guard import inspect
from flow import setup,measure,run,digest
import sys,json,time,shutil,resource

here=Path(__file__).resolve().parent
expected=json.loads((here/'kit/expected.json').read_text())
controls=['abc','fast','map','area','twice']
methods=controls+['scalar','flow','17','42','93','q8']
def weights(name):
    if name=='flow':return np.zeros(132)
    data=json.loads((here/('int8.json' if name=='q8' else 'scalar.json' if name=='scalar' else f'policy{name}.json')).read_text())
    return np.array(data['weights'])*data.get('scale',1)
def render(g,cover,src,rtl):
    text=re.search(r'(?s)module .*?;',src)[0]+'\n'+'\n'.join(re.findall(r'^  (?:input|output) .*?;',src,re.M))+'\n'
    names={0:"1'b0",1:"1'b1"}
    for i,x in enumerate(g.inputs):names[x]=g.symbols['i'+str(i)]
    for t in cover:
        names[t]='tr_'+str(t)
        text+='wire '+names[t]+';\n'
    for t,(name,ch) in cover.items():
        pins,fn,_=cells()[name]
        ports=dict(zip(pins,[names[x] for x in ch]+[names[t]]))
        if rtl:
            expr=re.sub('[A-Z][A-Z0-9]*',lambda m:ports[m[0]],fn)
            text+=f'assign {names[t]} = {expr};\n'
        else:text+=f'{name} c{t} ('+', '.join(f'.{p}({v})' for p,v in ports.items())+');\n'
    for j,x in enumerate(g.out):text+=f"assign {g.symbols['o'+str(j)]} = {names[x]};\n"
    return text+'endmodule\n'

def proof(d,name,top):
    run(d,name+'proof',['yosys','-s',name+'proof.ys'],f"""read_liberty -ignore_miss_func cells.lib
read_verilog {name}.v
hierarchy -check -top {top}
flatten
proc
opt
techmap
opt
check -assert
aigmap
clean
write_aiger -symbols {name}.aig
""")
    result=run(d,name+'cec',['yosys-abc','-c',f'cec gold.aig {name}.aig'])
    if 'Networks are equivalent' not in result:raise ValueError('CEC failed')

def cpu():
    return sum(sum(resource.getrusage(t)[:2]) for t in [resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN])

def evaluate(src,d,top,selected=methods,manifest=expected):
    def assess(name,top,mapping):
        try:return measure(d,name,top,mapping=mapping)
        except ValueError as e:
            if str(e)!='incomplete mapping or timing':raise
            inspect(d,name,top,r)
            return {}
    start=cpu()
    setup(d)
    for ext in ('v','aig','aag'):
        b=(src/(top+'.'+ext)).read_bytes()
        if digest(b)!=manifest[top][ext+'_sha256']:raise ValueError('unpinned source')
        (d/('gold.'+ext)).write_bytes(b)
    source=(d/'gold.v').read_text()
    (d/'result.v').write_text(source)
    rows={}
    graph=None
    for name in selected:
        t=cpu()
        r=rows[name]={}
        try:
            if name in controls:
                (d/(name+'.v')).write_text(source)
                script={'abc':'','fast':' -fast','twice':'\nclean\nread_liberty -ignore_miss_func cells.lib\nflatten\nopt\ntechmap\nopt\nabc -liberty cells.lib','map':' -script +strash;dc2;map','area':' -script +strash;ifraig;scorr;dc2;&get,-n;&dch,-f;&nf,-a;&put'}[name]
                r.update(assess(name,top,mapping='abc -liberty cells.lib'+script))
            else:
                if graph is None:
                    run(d,'dc',['yosys-abc','-c','read_aiger gold.aig; strash; ifraig; scorr; dc2; write_aiger -s front.aig'])
                    run(d,'front',['yosys','-p','read_aiger front.aig; write_aiger -symbols -ascii front.aag'])
                    graph=Graph(d/'front.aag')
                    r['frontend_cpu']=round(cpu()-t,3)
                w=weights(name)
                a,cover=graph.solve(w,6)
                r['predicted']=a
                for rtl in (False,True):
                    (d/(name+('_rtl' if rtl else '')+'.v')).write_text(render(graph,cover,source,rtl))
                r.update(assess(name,top,mapping=None))
                if abs(a-r['area'])>.0001:raise ValueError('area mismatch')
                proof(d,name+'_rtl',top)
            proof(d,name+'_mapped',top)
            r['verified']=True
        except Exception as ex:r['error']=str(ex)[:100]
        r['cpu']=round(cpu()-t,3)
        print(top,name,r,flush=True)
    (d/'report.json').write_text(json.dumps(rows,indent=2)+'\n')
    return rows

if __name__=='__main__':
    evaluate(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
