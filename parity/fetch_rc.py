from physical import FILES
from pathlib import Path
import urllib.request,hashlib,sys
root=Path(sys.argv[1])
root.mkdir(parents=True,exist_ok=True)
for f,h in FILES.items():
    data=urllib.request.urlopen('https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/fc0dd4c957424d16dc6dfe28e8f4ab47b42ee611/flow/platforms/nangate45/'+f,timeout=30).read()
    if hashlib.sha256(data).hexdigest()!=h:raise ValueError(f)
    (root/f).write_bytes(data)
