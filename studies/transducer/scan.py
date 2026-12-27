"""Measure exact residual width on already-public development inputs."""
from residual_states import (groupings,Universe,unfold,sha,digest,Counter,Path,require,raw,time)
from compiler import Compiler
import subprocess,tempfile,json,argparse,sys


def read(path):
    if path.suffix=='.json':data=json.loads(path.read_bytes())
    else:
        with tempfile.TemporaryDirectory(prefix='width-') as tmp:
            d=Path(tmp)
            # Profiling only. These files come from the existing source
            # reconstruction, and are never used as acceptance evidence.
            (d/'source.v').write_bytes(path.read_bytes())
            p=subprocess.run(['yosys','-Q','-T','-p',
               'read_verilog -noautowire source.v; hierarchy -auto-top; proc; opt; check -assert; write_json out.json'],
               cwd=d,timeout=180,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            require(p.returncode==0,'frontend')
            data=json.loads((d/'out.json').read_bytes())
    modules=data['modules']
    require(len(modules)==1,'hierarchy')
    top,mod=next(iter(modules.items()))
    g=Compiler(mod).run()
    return top,mod['ports'],g


def profile(g,blocks,limit):
    u=Universe(tuple(v for b in blocks for v in b),cap=30000)
    values=u.load(g)
    steps=list(map(len,blocks))
    result=dict(bdd=len(u.nodes))
    try:
        chain=unfold(u,values,steps,cap=limit)
        result['all']=dict(width=chain.width,choices=sum(z>2 for z in chain.sizes),
                  total=len(chain.stages),sha=digest(chain))
        return result
    except ValueError as error:
        if str(error)!='state cap':raise
    # Treat each primary output independently on the same input order.
    s=Counter()
    for x in values:
        if u.dep[x>>1].bit_count()<4:continue
        try:c=unfold(u,[x],steps,cap=limit)
        except ValueError as error:
            if str(error)!='state cap':raise
            s['large']+=1
        else:
            s.update(small=1,ge3=int(c.width>2),choices=sum(z>2 for z in c.sizes))
    result['separate']=dict(s)
    return result


def evaluate(a):
    table=[]
    for file in sorted(a.inputs.glob('*.'+a.ext)):
        tick=time.process_time()
        try:top,ports,g=read(file)
        except (ValueError,KeyError) as ex:
            print(file.stem,'unhandled',type(ex).__name__,str(ex)[:30],flush=True)
            continue
        row=dict(case=file.stem,pins=g.n,outputs=len(g.out),size=len(g.gates)-1-g.n,scans=[])
        for j,blocks in enumerate(groupings(ports)):
            try:r=profile(g,blocks,a.cap)
            except ValueError as error:r=dict(error=str(error))
            row['scans'].append(r)
        row['cpu']=time.process_time()-tick
        table.append(row)
        full=[s['all']['width'] for s in row['scans'] if 'all' in s]
        partial=[s.get('separate',{}).get('ge3',0) for s in row['scans']]
        print(file.stem,g.n,len(g.out),row['size'],min(full or [None]),max(partial or [0]),
              round(row['cpu'],4),flush=True)
    a.out.write_bytes(raw(table))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--cap',type=int,default=12)
    p.add_argument('--ext',choices=['v','json'],default='v')
    evaluate(p.parse_args())
