"""Exercise success, no gain, unsupported input and absent-library rollback."""
from optimize import *
def main():
    with tempfile.TemporaryDirectory(dir='.') as td:
        td=Path(td)
        assert not optimize(construct(16,'add').encode(),td/'no-contract')['accepted']
        for i,(data,expected) in enumerate([(construct(16,'add').encode(),True),
                                           (construct(32,'add').encode(),False),
                                           (b'module top(input clk); endmodule\n',False),
                                           (construct(16,'add').encode(),False)]):
            path=td/str(i)
            if i==3:os.environ['LIB']='missing-test-library'
            r=optimize(data,path,nangate45_2ns=True)
            assert r['accepted']==expected,(i,r)
            assert ((path/'result.v').read_bytes()!=data)==expected
            print(i,r)
if __name__=='__main__':main()
