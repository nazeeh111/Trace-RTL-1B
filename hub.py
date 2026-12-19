"""Stage a clean snapshot of trained research exports without local caches."""
import hashlib,subprocess,sys
from pathlib import Path
def stage(out):
    root=Path(__file__).resolve().parent
    out.mkdir(parents=True,exist_ok=False)
    names=subprocess.check_output(['git','ls-files','-z'],cwd=root).decode().strip('\0').split('\0')
    for name in names:
        if name.endswith(('.pt','.log','.mp4')) or name.startswith('results/comparator8/'):continue
        b=subprocess.check_output(['git','show','HEAD:'+name],cwd=root)
        if name=='README.md':
            b=b'''---
license: mit
tags:
- verilog
- logic-synthesis
- experimental
- quantized
---
'''+b.replace(b'](parity/walkthrough.mp4)',b'](https://github.com/nazeeh111/Trace-RTL-1B/blob/main/parity/walkthrough.mp4)').replace(b'](demo.mp4)',b'](https://github.com/nazeeh111/Trace-RTL-1B/blob/main/demo.mp4)')
            b=b.replace(b'](cover/walkthrough.mp4)',b'](https://github.com/nazeeh111/Trace-RTL-1B/blob/main/cover/walkthrough.mp4)')
            b=b.split(b'## Earlier CPU experiments')[0]+b'Full logs, earlier experiments, prerequisites and releases are on [GitHub](https://github.com/nazeeh111/Trace-RTL-1B). Use the full Git checkout to reproduce all experiments.\n\n'+(root/'parity/README.md').read_bytes()
        dest=out/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(b)
    files=sorted(p for p in out.rglob('*') if p.is_file())
    (out/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(out))+'\n' for p in files))
if __name__=='__main__':stage(Path(sys.argv[1]))
