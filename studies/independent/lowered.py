"""Prove a binary proposal graph separately when an internal label is unknown.

This optional, exploratory lowering only changes the input representation
seen by proposers. All proofs and reference maps still start from the exact
registered RTL. A timeout, uncertainty or protected port is fatal.
"""
from qualification import (Path,ROOT,sha,raw,require,yosys,read,retain_sign,
                           prove,screen,cpu,argparse,time)
import tempfile
from boundary import strip


def version():
    return sha(b''.join((ROOT/f).read_bytes() for f in ('lowered.py','boundary.py','qualification.py')))


def undefined(graph):
    count=0
    for cell in graph['cells'].values():
        for group in cell['connections'].values():
            count+=sum(bit in ('x','z') for bit in group)
    for port in graph['ports'].values():
        require(not any(bit in ('x','z') for bit in port['bits']),'unknown port')
    return count


def lower(folder,source,top,graph):
    before=cpu()
    tic=time.monotonic()
    ports=screen(graph)
    found=undefined(graph)
    require(found>0,'no internal unknowns')
    ordered,h,y=strip(source)
    require(not h,'ambiguous hint')
    (folder/'source.v').write_bytes(ordered)
    begin=f'''read_verilog -noautowire source.v
hierarchy -check -top {top}
proc -norom
flatten
check -assert
'''
    # Run without custom X assignments or behavioral assumptions.
    yosys(folder,'binary',begin+f'''write_json initial.json
synth -top {top}
aigmap
clean
check -assert
write_verilog -noattr shell.v
''')
    require(screen(read(folder/'initial.json')['modules'][top])==ports,'input contract')
    retain_sign(folder/'shell.v',ports)
    prove(folder,top,begin,ports)
    # Preserve the proven enumeration and independently check definedness
    # of the shell itself before allowing internal program construction.
    signals=','.join(k for k,kind,*_ in ports if kind=='output')
    log=yosys(folder,'proposal',f'''read_verilog -noautowire shell.v
hierarchy -check -top {top}
proc
flatten
opt
check -assert
write_json candidate.json
sat -enable_undef -set-def-inputs -set-any-undef {signals}
''')
    mod=read(folder/'candidate.json')['modules'][top]
    require(log.count(b'Import any_undef constraint')==1 and
            log.count(b'SAT solving finished - no model found.')==1,'proposal definedness')
    require(screen(mod)==ports and not undefined(mod) and 0<len(mod['cells'])<=12000,'unsupported graph')
    rec=dict(version=version(),source=sha(source),spec=sha(ordered),cells=len(mod['cells']),
             before=found,after=0,top=top,sat=True,defined=True,interface=sha(raw(ports)),
             evidence={k:sha((folder/(k+'.txt')).read_bytes()) for k in ('defined','miter','proposal')},
             sha=sha((folder/'shell.v').read_bytes()),cpu=cpu()-before,wall=time.monotonic()-tic)
    return mod,rec


def inspect(root,design):
    from aiger_adapter import proof
    src=(root/design['file']).read_bytes()
    top=design['top']
    require(sha(src)==design['sha256'],'changed design')
    with tempfile.TemporaryDirectory(dir=root) as fn:
        d=Path(fn)
        mod,canonical=proof.inspect_source(src,top,d/'raw',True)
        require(canonical,'unpinned source')
        if not undefined(mod):return dict(top=top,status='direct')
        output,info=lower(d,src,top,mod)
        return info


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--only',nargs='+',required=True)
    args=p.parse_args()
    rows={k['id']:k for k in read(ROOT/'cases.json')}
    failures=[]
    for name in args.only:
        try:
            summary=inspect(args.root.resolve(),rows[name])
            print(name,summary.get('before',0),summary.get('cells',0),summary.get('cpu'),flush=True)
        except ValueError as e:
            print(name,type(e).__name__,str(e)[:90],flush=True)
            failures.append(name)
    require(not failures,'incomplete proof')
