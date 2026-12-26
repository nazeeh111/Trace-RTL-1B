"""Diagnostic remapping of extracted regions and entire compiler graphs.

This never returns or accepts RTL. Source-level release still requires
the independent, fixed implementation contract and RTL proof engine.
"""
from slices import (load,choose,splice,Path,uniform,FORGE,sys,check,fingerprint)
from oracle import DP,greedy,revision,read,sha
from tablegen import write
from radix import lower
import argparse
import tempfile
import subprocess
import time
sys.path.insert(0,str(FORGE/'order'))
from map_cost import measured,cpu,stamp


def equivalence(old,new):
    check(old.n==new.n and len(old.out)==len(new.out),'shape change')
    with tempfile.TemporaryDirectory() as folder:
        d=Path(folder)
        for g,name in [(old,'original'),(new,'changed')]:
            (d/(name+'.aig')).write_bytes(g.binary())
        p=subprocess.run(['yosys-abc','-c','cec original.aig changed.aig'],cwd=d,timeout=180,
           stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        report=p.stdout.decode(errors='replace')
        check(p.returncode==0 and 'Networks are equivalent' in report and 'NOT EQUIVALENT' not in report.upper(),
              'ABC failed to verify the change')
        return sha(p.stdout)


def fixed(g,regions):
    yield 'compiler',g
    yield 'radix',lower(g)[0]
    for b in (1,2,3):
        for d in (0,1):
            yield f'uniform{b}{d}',splice(g,regions,[uniform(r.table.selectors,b,d) for r in regions])
    yield 'greedy',splice(g,regions,[greedy(r.table.data)[1] for r in regions])
    yield 'axial',splice(g,regions,[DP(r.table.data).best[1] for r in regions])


def run(a):
    if a.model:
        from chooser import decode,torch,restore
        torch.set_num_threads(1)
        net,meta=restore(a.model)
        def methods(g,regions):
            for tag,lift in [('choice',True),('plain',False)]:
                schedule=[decode(net,r.table,lift)[1] for r in regions]
                yield tag,splice(g,regions,schedule)
    else:methods=fixed
    a.out.mkdir(parents=True,exist_ok=True)
    cfg=dict(recipe=sha(Path(__file__).read_bytes()),compiler=fingerprint(),policy=revision(),
             model=sha(a.model.read_bytes()) if a.model else None,flow=stamp())
    begin=cpu()
    start=time.monotonic()
    files=sorted(a.input.glob('*.aig'),key=lambda p:(not p.stem.startswith('aq_fadd_shift_sub'),p.stem))
    for file in files:
        if a.only and file.stem not in a.only:continue
        g=load(file)
        record=dict(config=cfg,input=sha(g.binary()),design=file.stem)
        folder=a.out/file.stem
        folder.mkdir(exist_ok=True)
        tick=cpu()
        regions,examined=choose(g)
        meta=dict(examined=examined,found=len(regions),cpu=cpu()-tick)
        print('start',file.stem,len(regions),flush=True)
        seen={}
        tick=cpu()
        for name,graph in methods(g,regions):
            dur=cpu()-tick
            path=folder/(name+'.json')
            h=sha(graph.binary())
            if path.exists():
                data=read(path)
                check(data['context']==record and data['graph']==h,'diagnostic changed')
            elif h in seen:
                data=dict(seen[h],reuse=seen[h]['name'],name=name,seconds=0.,synthesis=dur)
                write(path,data)
            else:
                began=cpu()
                data=dict(context=record,graph=h,name=name,region=meta,size=list(graph.score()),synthesis=dur)
                try:
                    data['cec']=equivalence(g,graph)
                    data['proof_cpu']=cpu()-began
                    area,slack,mapping=measured([graph])[0]
                    data.update(area=area,slack=slack,mapping=mapping)
                except KeyError as err:
                    if err.args not in [('_const0_',),('_const1_',)]:raise
                    # The isolated mapper cannot price constant endpoints.
                    # Do not drop them or credit a partial implementation.
                    data.update(error='unsupported constant cell',error_hash=sha(str(err).encode()))
                except (ValueError,ArithmeticError,subprocess.TimeoutExpired) as err:
                    data.update(error=type(err).__name__,error_hash=sha(str(err).encode()))
                data['seconds']=cpu()-began
                write(path,data)
            seen[h]=data
            print(file.stem,name,data['size'],data.get('area'),data.get('slack'),
                  round(data['seconds'],3),flush=True)
            tick=cpu()
    print('done',round(cpu()-begin,3),round(time.monotonic()-start,3))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--only',nargs='+')
    p.add_argument('--model',type=Path)
    run(p.parse_args())
