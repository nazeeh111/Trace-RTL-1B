"""The earlier structural rewrite, now subject to the full comparison gate."""
from proof import Path,run,digest
from audit import validate
import tempfile

RECIPES={'lut4':'abc -lut 4','aig':'abc -g AND','simple':'abc -g simple'}

def propose(src,top,style):
    """Call only on a front-end checked source, at a fixed three-style budget."""
    validate(top)
    script=RECIPES[style]
    # EQY matches public internal names by default. A numbered wire in a
    # synthesized source can represent an entirely different signal after
    # ABC. Emit fresh private implementation names, leaving all ports alone.
    prefix='tr_abc_'
    while prefix.encode() in src:prefix+='z'
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        (d/'source.v').write_bytes(src)
        run(d,'structural',['yosys','-s','structural.ys'],f'''read_verilog -noautowire source.v
synth -top {top} -noabc
{script}
clean -purge
rename -hide
rename -enumerate -pattern {prefix}%
check -assert
write_verilog -noattr gate.v
''')
        raw=(d/'gate.v').read_bytes()
        return raw,dict(method='structural',mode=style,candidate=digest(raw))

