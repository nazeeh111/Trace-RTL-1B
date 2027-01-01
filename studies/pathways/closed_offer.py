"""Read one normalized combinational module and return a JSON list of offers.

The caller controls the trusted store, fingerprint and policy. A packet
cannot select a different store or include previous evaluation evidence.
This is a static proposal interface. It cannot accept or install a design.
"""
import argparse
from contextlib import redirect_stdout
import io,json,os,sys
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
with redirect_stdout(io.StringIO()):
    import closed_packet as packet


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--store',type=Path,required=True)
    ap.add_argument('--weights',required=True)
    ap.add_argument('--mode',choices=tuple(packet.MODELS),default='mapper')
    args=ap.parse_args()
    data=json.load(sys.stdin)
    packet.check(isinstance(data,dict) and isinstance(data.get('top'),str) and
                 isinstance(data.get('module'),dict) and not data.get('history',[]),
                 'expected normalized top and module with empty history')
    packet.check('weights' not in data or data['weights']==args.weights,'wrong packet weights')
    folder=args.store.resolve(strict=True)
    packet.check('store' not in data or data['store']==str(folder),'wrong packet store')
    request=dict(top=data['top'],module=data['module'],store=str(folder),weights=args.weights,history=[])
    with redirect_stdout(io.StringIO()):result=packet.propose(request,args.mode)
    sys.stdout.buffer.write(packet.raw(result)+b'\n')


if __name__=='__main__':main()

