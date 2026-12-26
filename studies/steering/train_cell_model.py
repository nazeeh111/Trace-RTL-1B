"""Control for architecture with the original trajectory training protocol."""
from unittest.mock import patch
import argparse
from cell_model import Costs,save,restore,records,database,Path,sha,code
import train_simulator as trainer


def revision():return sha(Path(__file__).read_bytes()+code().encode()+Path(trainer.__file__).read_bytes())


def run(a):
    with patch.multiple(trainer,revision=revision,save=save,restore=restore,Simulator=Costs,
                        records=records,open_sequence=database):
        trainer.train(a)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','db','out'):p.add_argument(k,type=Path)
    p.add_argument('--counts-only',action='store_true',dest='structure')
    for flag in ['blind','shuffle']:p.add_argument('--'+flag,action='store_true')
    for k,v in dict(count=840,val=140,seed=431,width=32,rounds=1,epochs=24,contrast=.18,
                    until=0,batch=16,rate=.0018).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
