"""Reconstruct non-inverted OpenTitan memory parity encoder fixtures."""
from pathlib import Path
import hashlib,json,sys,urllib.request
REV='e20344f3c08ddb367f531efc42620d97da4e8117'
URL='https://raw.githubusercontent.com/lowRISC/opentitan/'+REV+'/hw/ip/prim/rtl/prim_secded_{}_enc.sv'
if __name__=='__main__':
    root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True)
    for f,h in json.loads(Path(__file__).with_name('sources.json').read_text()).items():
        b=urllib.request.urlopen(URL.format(f),timeout=45).read()
        if hashlib.sha256(b).hexdigest()!=h: raise ValueError('source hash mismatch')
        (root/(f+'.sv')).write_bytes(b)
