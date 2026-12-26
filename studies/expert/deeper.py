"""Controlled extension of the fixed support decoder's supervision.

Use identical observations, seeds, batches and validation criteria to
spectrum_fit.py. Replace *training* targets only when the deeper solver
returns a witness. N > 6 has only two survival bins, so the exact choice
sets for depth three or four supervise its common >2 policy. The hazard
target remains censored to the original depth in every comparison.
"""
from overlay import Overlay,code as label_code,Path,check,sha,INDEX
from augment import paired
from spectrum_fit import (LABELS,np,argparse,defaultdict,version as old_version)
from unittest.mock import patch
import spectrum_fit


def train(a):
    path=a.overlay
    del a.overlay
    check(a.limit>0 and a.limit%192==0,'use a complete training prefix')
    refined=Overlay(path,INDEX,a.limit,'fit',a.limit)
    key=sha(Path(__file__).read_bytes()+(label_code()+old_version()+refined.tag).encode())
    original=spectrum_fit.stripe
    def stripe(db,aux,fold,s,limit):
        if fold!='fit':return original(db,aux,fold,s,limit)
        group=defaultdict(list)
        for row in paired(db,aux,fold,s,limit=limit):
            r,n,x,y,c,src,d,t,f=refined.apply(row)
            # The decoder has no three-gate hazard class for n>6. Keep
            # the exact positive mask but use the original duration bin.
            hazard=4 if d==3 and n>6 else d
            old=row[6]
            check((old==2)==(hazard==2) and (n>6 or (old==3)==(hazard==3)),'changed hazard')
            group[n].append((np.concatenate((x,f),axis=1),y.copy(),c.copy(),src,hazard,t))
        return group
    print('deep target commitment',refined.tag,refined.stats)
    with patch.object(spectrum_fit,'stripe',stripe),patch.object(spectrum_fit,'version',lambda:key):
        spectrum_fit.run(a)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('targets','support','overlay','out'):p.add_argument(k,type=Path)
    p.add_argument('--label',choices=tuple(LABELS),default='cells')
    p.add_argument('--mode',choices=('full','unsigned','polarity','plain','local'),default='full')
    for k,v in dict(seed=849,width=32,layers=1,epochs=5,cap=6144,every=6,until=0,
                    limit=11520,stripes=0,lr=.0025,branch=.45,survival=.3,coverage=.23,exact=1.2).items():
        p.add_argument('--'+k,type=type(v),default=v)
    train(p.parse_args())
