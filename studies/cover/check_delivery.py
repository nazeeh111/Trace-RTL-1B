"""Exercise real front ends, SAT, EQY, timing, return-original and evidence replay."""
from deploy import optimize, CONTRACT, HERE, Path, digest, check, json, cpu, torch
from synthetic import Task
from unittest.mock import patch
import tempfile
import sys


def run(path):
    t=cpu()
    source=Task(2).render(0).encode()
    counter=0
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        def reject(src,*,contract=CONTRACT,**kwargs):
            nonlocal counter
            d=root/str(counter)
            output,report=optimize(src,'top',d,contract=contract,**kwargs)
            check(not report['accepted'] and output==src and report['result']==report['source']==digest(src)
                  and (d/'result.v').read_bytes()==src and not json.loads((d/'report.json').read_bytes())['accepted'],
                  'unsafe output')
            print(counter,report['reason'],flush=True)
            counter+=1
            return report

        reject(source,contract=None)
        reject(source,contract='foreign clock period')
        reject(source,benchmark=True)
        for raw in [
          'module top(input a,clk, output reg y);always @(posedge clk) y <= a;endmodule',
          'module top(input a,rst_n, output y);assign y = a & rst_n;endmodule',
          'module top(input a,reset, output y);assign y = a;endmodule',
          'module top(input a, output y);always @* assume(a); assign y = a;endmodule',
          "module top(input a, output y);assign y = a ? 1'b1 : 1'bx;endmodule",
          'module top(input a, output y);assign y = a; // synthesis translate_off\nendmodule',
        ]:reject((raw+'\n').encode())
        bad=root/'corrupt.safetensors'
        bad.write_bytes(b'invalid checkpoint')
        reject(source,checkpoint=bad)
        d=root/'success'
        result,r=optimize(source,'top',d,checkpoint=path,contract=CONTRACT,policy='cleanup')
        check(r['accepted'] and result!=source and r['generation']['precision']=='int8','functional smoke test')
        check(r['measured_area']==81.396 and r['slack']>1. and r['saving']>0,'unexpected PPA')
        out,repeated=optimize(source,'top',root/'independent',contract=CONTRACT,replay=d)
        check(repeated['accepted'] and repeated['result']==r['result'] and out==result,'failed replay')
        reject(source,replay=d,best_of_eight=True)
        reject(source,replay=d,platform=root/'wrong-flow')
        reject(source+b'\n',replay=d)
        (d/'result.v').write_bytes(source)
        reject(source,replay=d)
        (d/'result.v').write_bytes(result)
        rename=Path.replace
        def fail(candidate,target):
            if candidate.name=='delivery.partial':raise OSError('simulated failed commit')
            return rename(candidate,target)
        with patch.object(Path,'replace',fail):
            note=reject(source,replay=d)
            check(note['reason']=='delivery write failed','wrong write handling')
        (d/'report.json').write_text(json.dumps(dict(r,saving=1.)))
        note=reject(source,replay=d)
        check('replay changed' in note['reason'],'changed summary')
        r['evidence']['independent']['result_impl']['area']*=.5
        (d/'report.json').write_text(json.dumps(r))
        note=reject(source,replay=d)
        check('replay changed' in note['reason'],'wrong reason for failed replay')
        # A stale claim and a matching candidate digest cannot suppress
        # fresh verification of a non-equivalent proposal.
        changed=source.split(b'\n',1)[0]+b'\nassign y = ~a;\nendmodule\n'
        check(changed!=source,'fault generation')
        (d/'result.v').write_bytes(changed)
        r['result']=r['candidate']=digest(changed)
        (d/'report.json').write_text(json.dumps(r))
        note=reject(source,replay=d)
        check('proof failed' in note['reason'],'failed to rerun proof')
    print(json.dumps(dict(rejected=counter,accepted=2,cpu=cpu()-t,verified=True)))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'weights/price643-int8.safetensors')
