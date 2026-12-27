"""Recover from an AIGER serialization error with an extra SAT obligation.

For a separate sensitivity analysis only. No source, constraints, map
recipe or optimizer changes. Any undefined top-level behavior or failed
equivalence check rejects the proposal under the same binary contract.
"""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import hashlib
import re
import sys
import json

HERE=Path(__file__).resolve().parent
PANEL=HERE.parents[1]/'forge'/'evaluation'
sys.path.insert(0,str(PANEL))
import proof
import audit
import physical

DIRECT=audit.aig
ERROR=b"ERROR: Design contains 'x' or 'z' bits."


def signature():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def required(ok,reason):
    if not ok:raise ValueError(reason)


def unpack(d,blob):
    # Yosys 0.33's -wideports consumes a map file, while its embedded
    # symbols reader leaves scalar 'bus[i]' ports. Parse the appended
    # symbol table and supply it as a map. Keep the binary graph intact.
    line,_,_=blob.partition(b'\n')
    tag,m,ni,l,no,na=line.split()
    m,ni,l,no,na=map(int,(m,ni,l,no,na))
    required(tag==b'aig' and m==ni+na and not l and ni>0 and no>0,'AIG header')
    offset=len(line)+1
    for _ in range(no):
        end=blob.index(b'\n',offset)
        required(blob[offset:end].isdigit() and int(blob[offset:end])<2*m+2,'AIG literal')
        offset=end+1
    for _ in range(2*na):
        begin=offset
        while blob[offset]&128:offset+=1
        offset+=1
        required(1<=offset-begin<=5,'AIG record')
    lines=[]
    used=set()
    ports=set()
    for data in blob[offset:].splitlines():
        if data==b'c':break
        match=re.fullmatch(rb'([io])(\d+) ([a-zA-Z_]\w*)(?:\[(\d+)\])?',data)
        required(match,'AIG name')
        kind,pos,name,bit=match.groups()
        pos=int(pos)
        key=(name,int(bit or 0))
        required((kind,pos) not in used and pos<(ni if kind==b'i' else no)
                 and key not in ports,'port name conflict')
        used.add((kind,pos))
        ports.add(key)
        lines.append('%s %d %d %s\n'%('input' if kind==b'i' else 'output',pos,key[1],name.decode()))
    required(len(used)==ni+no,'missing symbol')
    (d/'ports.map').write_text(''.join(lines))
    (d/'payload.aig').write_bytes(blob[:offset]+b'c\n')
    return offset


def readback(d,top):
    """Prove the actual binary .aig, using the original port names."""
    audit.validate(top)
    src=(d/'spec.v').read_bytes()
    blob=(d/'spec.aig').read_bytes()
    pos=unpack(d,blob)
    text=audit.run(d,'bridge_verify',['yosys','-s','bridge_verify.ys'],f'''read_verilog -noautowire spec.v
hierarchy -check -top {top}
proc
flatten
check -assert
rename {top} spec_raw
design -stash rtl
read_aiger -map ports.map -wideports -module_name spec_export payload.aig
hierarchy -check -top spec_export
check -assert
design -copy-from rtl spec_raw
miter -equiv -flatten spec_raw spec_export comparison
prep -top comparison
check -assert
sat -enable_undef -set-def-inputs -verify -prove trigger 0
''')
    required(text.count('SAT proof finished - no model found: SUCCESS!')==1,'incomplete readback check')
    required((d/'payload.aig').read_bytes()==blob[:pos]+b'c\n','binary graph changed')
    required(src==(d/'spec.v').read_bytes() and blob==(d/'spec.aig').read_bytes(),'artifact changed')
    return dict(version=signature(),top=top,spec=audit.digest(src),aig=audit.digest(blob),readback_sat=True)


def recover(d,top):
    audit.validate(top)
    # Do not ignore a failure of the defined-output test, even if a
    # caller reaches this routine without a preceding implementation.
    before=(d/'spec.v').read_bytes()
    interface=audit.frontend(d,'spec',top)
    audit.all_defined(d,'spec',top,interface)
    audit.run(d,'bridge',['yosys','-s','bridge.ys'],f'''read_verilog -noautowire spec.v
hierarchy -check -top {top}
proc -norom
flatten
check -assert
synth -top {top}
aigmap
clean
check -assert
write_aiger -symbols spec.aig
''')
    required(before==(d/'spec.v').read_bytes(),'changed source')
    evidence=readback(d,top)
    evidence.update(defined=True)
    audit.write(d/'spec_bridge.json',evidence)
    return evidence


def aig(d,name,top,mapped=False):
    try:return DIRECT(d,name,top,mapped)
    except ValueError:
        if name!='spec' or mapped or ERROR not in (d/'specaig.log').read_bytes():raise
        recover(d,top)


@contextmanager
def using():
    with patch.object(proof,'aig',aig),patch.object(audit,'aig',aig),patch.object(physical,'aig',aig):
        yield


def self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder)
        body=b'module q(input [2:0] a, input b, output y);assign y=(^a)&b;endmodule'
        (p/'spec.v').write_bytes(body)
        result=recover(p,'q')
        required(result['readback_sat'],'readback')
        (p/'spec.v').write_bytes(body.replace(b'&b',b'|b'))
        try:readback(p,'q')
        except ValueError:
            required(b'proof did fail' in (p/'bridge_verify.log').read_bytes(),'wrong failure')
        else:raise AssertionError('different behavior')
        (p/'spec.v').write_bytes(body.replace(b'(^a)&b',b"b ? a[0] : 1'bx"))
        try:recover(p,'q')
        except ValueError:pass
        else:raise AssertionError('incomplete specification')
        print('passed readback, changed function, undefined output',flush=True)


if __name__=='__main__':self_test()
