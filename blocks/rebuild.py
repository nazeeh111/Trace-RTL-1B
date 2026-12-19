"""Frozen evaluation inputs. Run inside a new directory, outside the source tree."""
import argparse,hashlib,json,pathlib,subprocess,sys,urllib.request
from pathlib import Path
here=Path(__file__).resolve().parent

def parse():
    parser=argparse.ArgumentParser()
    parser.add_argument('--offline',action='store_true',help='Verify existing raw/ without network access')
    return parser.parse_args()

if __name__=='__main__':
    args=parse()
    if not __debug__: raise RuntimeError('Do not disable assertions during verification')
    for relative,(url,sha) in json.loads((here/'source.json').read_text()).items():
        dst=Path(relative)
        if dst.is_absolute() or '..' in dst.parts or dst.parts[0]!='raw':
            raise ValueError(relative)
        if dst.exists():
            payload=dst.read_bytes()
        elif not args.offline:
            print(f'Fetching {relative}',flush=True)
            with urllib.request.urlopen(url,timeout=45) as stream:
                payload=stream.read()
        else:
            raise FileNotFoundError(dst)
        if hashlib.sha256(payload).hexdigest()!=sha:
            raise ValueError(f'Input mismatch: {relative}')
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():dst.write_bytes(payload)
    for stage in ('preprocess.py','validate.py'):
        subprocess.run([sys.executable,str(here/stage)],check=True)
    if json.loads(Path('evidence.json').read_text())!=json.loads((here/'expected.json').read_text()):
        raise RuntimeError('Unexpected elaborated content. Pin Yosys 0.33 (2584903a060).')
    print('All seven elaborations match pinned hashes and passed SAT equivalence.')
