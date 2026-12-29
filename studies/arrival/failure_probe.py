"""Diagnose a mapped candidate with the same emitted RTL and clock.

No proof or acceptance decision follows from this tool. Reconstruct both
the logic graph and the exact mapped netlist before reading path delays.
The private netlist and full path report remain temporary.
"""
from pressure_test import (cell,complete,require,library,processor,sources,torch,Path,rtl,
    rebuild,sha,raw,json,argparse,verify,cpu,Counter,write)
from audit import implement,setup,run,STEPS,parse_timing
from collections import defaultdict
import re,tempfile


def diagnostic(d,top,pins):
    report=run(d,'inspect',['openroad','-no_init','-threads','1','-exit','inspect.tcl'],f'''read_lef tech.lef
read_lef macro.lef
read_liberty cells.lib
read_verilog candidate_mapped.v
link_design {top}
'''+STEPS.replace('report_checks','report_checks -fields {fanout capacitance slew}'))
    return parse_timing(report,pins),report


def investigate(a):
    torch.set_num_threads(1)
    lib=library()
    seen=[]
    for key,src in sources(a):
        measured=json.loads((a.screens/(key+'.json')).read_bytes())
        m=measured['settings']
        require(m['source']==sha(src) and measured['seal']==sha(raw(measured['decisions'])),'source')
        rec,taps,proof=processor(src)
        s=rec.subject
        w=len(s.primary.word.c.result)
        body,meta=cell(tuple(t.rule for t in s.modes),w,lib,m['style'],m['encoding'])
        require(m['profile']==sha(raw([rec.material(),taps])) and
              raw(meta)==raw(measured['meta']) and raw(proof)==raw(m['proof']),'binding')
        for label in a.arms:
            k,j=label.split('.')
            point=measured['decisions'][k][int(j)-1]
            h=point['graph']
            original=measured['metrics'][h]
            tree=rebuild(w,point['program'])
            g=complete(rec,taps,body,tree,m['motion'])[0]
            require(sha(g.binary())==h and
                raw(verify(s,g))==raw(measured['checks'][h]['result']),'construction')
            text=rtl(s,g)
            require(sha(text)==measured['checks'][h]['rtl'],'emission')
            with tempfile.TemporaryDirectory(prefix='path-audit-') as temp:
                d=Path(temp)/'run'
                setup(d)
                (d/'candidate.v').write_bytes(text)
                news=implement(d,'candidate',s.top,prove=False)
                require(all(original[x]==news[x] for x in ('sha','slack','area','constants')),'mapping')
                slack,report=diagnostic(d,s.top,news['constants'])
                require(slack==news['slack'],'timing')
                print(key,label,h[:9],news['area'],slack,flush=True)
                data=json.loads((d/'candidate_mapped.json').read_bytes())['modules'][s.top]
                loads=Counter()
                cells={}
                for instance,t in data['cells'].items():
                    for port,direction in t['port_directions'].items():
                        for v in t['connections'][port]:
                            if direction=='input':loads[v]+=1
                            else:cells[v]=t['type']
                print('drivers',[(cells.get(i,'input'),c) for i,c in loads.most_common(12)],flush=True)
                if a.detail:
                    part=report[report.index('Startpoint'):report.index('data arrival time')]
                    print(part,flush=True)
        seen.append(key)
    require(seen==a.only,'source missing')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','screens'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--detail',action='store_true',help='local use only, contains path names')
    investigate(p.parse_args())
