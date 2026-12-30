"""Exercise the independent control decoder, ABI and whole-output proof."""
from pathlib import Path
from handoff import serialize
import hashlib,base64,subprocess,sys,json,tempfile
HERE=Path(__file__).resolve().parent
TARGET=HERE.parent/'choicecontrol/completion/deploy/lock.json'
SRC="""module local_test(input [1:0] z, input en, input [1:0] a, output [2:0] b);
 assign b = {en ? a == z : a[0] & z[0], en ? (a ^ z) : (a & z)};
endmodule
"""


def test():
    with tempfile.TemporaryDirectory() as path:
        root=Path(path)
        (root/'gold.v').write_text(SRC)
        def yosys(line):
            subprocess.run(['yosys','-qp',line],cwd=root,check=True)
        yosys('read_verilog -noautowire gold.v; prep -top local_test; write_json module.json')
        module=json.loads((root/'module.json').read_bytes())['modules']['local_test']
        assert list(module['ports'])==['z','en','a','b']
        for mode in ['learned','shuffled','compact','replicate','smooth','nearest','exhaustive']:
            msg=dict(module=module,top='local_test',mode='word_'+mode,
                     weights=hashlib.sha256(TARGET.read_bytes()).hexdigest())
            raw=subprocess.check_output([sys.executable,str(HERE/'complete_worker.py')],input=serialize(msg))
            choices=json.loads(raw)
            assert 1<=len(choices)<=3
            for item in choices:
                assert item['trace']['stats']['weight']==msg['weights']
                candidate=base64.b64decode(item['rtl'],validate=True)
                (root/'candidate.v').write_bytes(candidate)
                yosys('read_verilog -noautowire candidate.v; prep -top local_test; '
                      'write_json output.json; rename local_test proposed; '
                      'read_verilog -noautowire gold.v; proc; '
                      'miter -equiv -flatten local_test proposed m; '
                      'hierarchy -check -top m; sat -verify -prove trigger 0 m')
                other=json.loads((root/'output.json').read_bytes())['modules']['local_test']
                assert list(other['ports'])==list(module['ports'])
            print('checked',mode,len(choices),flush=True)


if __name__=='__main__':test()
