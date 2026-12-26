"""Train on identical live states with paired exact action targets."""
import follow as fit
from cost_frontier import stream,code as labels,sha,Path,check
from unittest.mock import patch
import argparse


prior=fit.code


def code():
    return sha(Path(__file__).read_bytes()+(prior()+labels()).encode())


def train(a):
    path=a.labels
    del a.labels
    def rows(source,limit):
        for i,j in zip(stream(source,limit,path,a.teacher),stream(source,limit,path,'cost'),strict=True):
            check(i[:6]==j[:6],'different training populations')
            # Every arm selects against the same validation targets.
            val=int(sha(('outer-partition-'+str(i[2])).encode())[:8],16)%10==3
            yield j if val else i
    with patch.multiple(fit,stream=rows,code=code):
        fit.run(a)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','labels','out'):p.add_argument(k,type=Path)
    p.add_argument('--teacher',choices=['witness','short','cost','complete'],required=True)
    p.add_argument('--mode',choices=['local','wire'],default='wire')
    for k,v in dict(seed=961,lr=.003,width=32,limit=11520,epochs=10,batch=64,
                    retirement=.55,until=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    train(p.parse_args())
