"""Build a portable Hub directory from selected pilot files. Never scan workspaces."""
from pathlib import Path
import shutil,json,hashlib,sys
def stage(out):
    root=Path(__file__).resolve().parent
    out.mkdir(parents=True,exist_ok=False)
    names=['LICENSE','MODEL.md','CAPACITY.md','general.py','policy.py','flow.py','model.py',
           'optimize.py','example.v','fetch.sh','requirements.txt','transfer.py','split.py',
           'train.py','bench.py','results/train.json','results/external.json','results/transfer.json',
           'results/transfer_summary.json','results/policy_train.json','results/training.json']
    names += [f'weights/{s}-{k}.npz' for s in [11,23,37] for k in ['base','base-q8','both-q8','final','ce-q8','area-q8','sft-q8']]
    names += [f'weights/selector-{s}.npz' for s in [11,23,37]]
    for name in names:
        target=out/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/name,target)
    (out/'README.md').write_text('''---
license: mit
tags:
- verilog
- rtl
- quantized
- experimental
---
# Trace RTL • small research pilots

This snapshot contains a 35,136-parameter byte ranker and 320-parameter resynthesis selectors trained from scratch. **No 1B weights.** Only standalone binary combinational circuits under the specified virtual 2 ns contract are eligible. Use the custom Python entry points after installing the dependencies. There is no Transformers auto-loader. Inspect downloaded scripts before running them.

'''+(root/'TRANSFER.md').read_text()+'\n'+(root/'MODEL.md').read_text())
    files=sorted(p for p in out.rglob('*') if p.is_file())
    (out/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(out))+'\n' for p in files))
if __name__=='__main__':stage(Path(sys.argv[1]))
