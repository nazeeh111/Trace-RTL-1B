"""Reconstruct CPU challenge circuits locally from pinned public upstream files."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from urllib.request import urlopen

KIT = Path(__file__).resolve().parent
SOURCES = json.loads((KIT/'sources.json').read_text())
CONFIG = {
    'hazard3_alu': ('Hazard3', 'hdl', 'arith/', ['shift_barrel','priority_encode','onehot_priority','onehot_encode']),
    'hazard3_branchcmp': ('Hazard3', 'hdl', 'arith/', []),
    'hazard3_shift_barrel': ('Hazard3', 'hdl', 'arith/', []),
    'id': ('tinyriscv', 'rtl/core', '', []),
    'ex': ('tinyriscv', 'rtl/core', '', []),
    'ctrl': ('tinyriscv', 'rtl/core', '', []),
    'serv_rf_if': ('serv', 'rtl', '', []),
    'or1200_mem2reg': ('or1200', 'rtl/verilog', '', []),
    'or1200_reg2mem': ('or1200', 'rtl/verilog', '', []),
}


def digest(blob):
    return sha256(blob).hexdigest()


def acquire(offline):
    for repo, spec in SOURCES.items():
        for name, checksum in spec['files'].items():
            path = Path('raw')/repo/name
            if not path.exists() and not offline:
                url = f"https://raw.githubusercontent.com/{spec['origin']}/{spec['commit']}/{name}"
                with urlopen(url, timeout=30) as stream:
                    blob = stream.read(2**20)
                if digest(blob) != checksum:
                    raise ValueError(url)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(blob)
            if digest(path.read_bytes()) != checksum:
                raise ValueError(path)


def yosys(script):
    result = subprocess.run(['yosys', '-Q', '-T', '-p', script], stderr=subprocess.STDOUT,
                            stdout=subprocess.PIPE, timeout=90)
    log = result.stdout.decode(errors='replace')
    if result.returncode:
        raise RuntimeError(log[-850:])
    return log


def build(name):
    repo, inc, sub, deps = CONFIG[name]
    folder = f'raw/{repo}/{inc}'
    inputs = ' '.join(f'{folder}/{sub}{f}.v' for f in [name]+['hazard3_'+d for d in deps])
    front = f"""read_verilog -sv -I{folder} {inputs}
hierarchy -check -top {name}
proc
flatten
check -assert
"""
    base = f'designs/{name}'
    yosys(front+f"""opt
check -assert
setundef -zero
write_verilog -noattr {base}.v
synth -top {name} -noabc
aigmap
clean
check -assert
write_aiger -symbols {base}.aig
write_aiger -ascii -symbols {base}.aag
""")
    log = yosys(front+f"""rename {name} before
read_verilog {base}.v
proc
rename {name} after
miter -equiv -flatten before after miter
prep -top miter
sat -enable_undef -set-def-inputs -prove trigger 0 -verify -show-inputs -show-outputs
""")
    success = 'SAT proof finished - no model found: SUCCESS!'
    if success not in log:
        raise RuntimeError(name)
    if re.search(r"\d+'[bho][01a-fA-F_]*[xXzZ]", Path(base+'.v').read_text()):
        raise ValueError('Undefined literal')
    lines = Path(base+'.aag').read_text().splitlines()
    header = lines[0]
    for kind, count in zip('io', (int(header.split()[2]), int(header.split()[4]))):
        symbols = [line.split(' ', 1) for line in lines if line.startswith(kind)]
        if (len(symbols) != count or
            {k for k, v in symbols} != {kind+str(i) for i in range(count)} or
            len({v for k, v in symbols}) != count or
            any(not re.fullmatch(r'[a-zA-Z_]\w*(\[\d+\])?', v) for k, v in symbols)):
            raise ValueError(f'Invalid {kind} symbols')
    Path('proofs').mkdir(exist_ok=True)
    Path('proofs', name+'.txt').write_text(log[log.rindex('Executing SAT pass'):])
    if int(header.split()[3]):
        raise ValueError('State detected')
    return {'raw_vs_normalized': success, 'header': header,
            **{ext+'_sha256': digest(Path(base+'.'+ext).read_bytes()) for ext in ['v','aag','aig']}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true')
    opts = parser.parse_args()
    acquire(opts.offline)
    Path('designs').mkdir(exist_ok=True)
    expected = json.loads((KIT/'expected.json').read_text())
    for name in CONFIG:
        rec = build(name)
        if rec != expected[name]:
            raise ValueError(f'Unexpected reconstruction for {name}: {rec}')
        print(name, rec['header'], rec['raw_vs_normalized'], flush=True)
