"""Optional bounded symbolic guidance for a frozen decoder.

Recompute the shortest feasible suffix from the actual live columns.
This is search, not a policy-only neural decision. An unproved prefix
never changes the RTL. Terminal solutions still need independent checks.
"""
from completions import optimal,address
from shrink import compatible
from collections import Counter
import numpy as np

class Guide:
    def __init__(self,model,depth=2):
        if depth not in (2,3):raise ValueError('lookahead')
        self.head=model
        self.model=getattr(model,'model',model)
        self.depth=depth
        self.statistics=Counter()

    def predict(self,batch):
        n=len(batch[0][0])
        if self.head=='contract':
            feat=compatible(batch)
            both,left,right,cost,sep=feat.transpose(2,0,1)
            small=np.minimum(left,right)
            scores=2.*(1.9*(both==0)-3*both+1.*(small==0)-2*small+.5*sep-.2*cost).astype(np.float32)
        else:scores=self.head.predict(batch).copy()
        if n>12 or any(p.mask.bit_length()>256 for _,p in batch):
            self.statistics.update(skipped=len(batch))
            return scores
        h=self.depth if n<=6 else 2
        distance,costs=optimal(batch,h)
        if np.any((distance==0)|(distance==1)):raise ArithmeticError('terminal already available')
        self.statistics.update({'budget'+str(h):len(batch),'reached'+str(h):int((distance>=2).sum())})
        idx=address(n)
        if not (distance>=2).any():return scores
        # Only eligible first moves in a minimum-length suffix receive
        # substantial mass. Penalize XOR gates by their actual count
        # within the suffix. The frozen prior breaks remaining ties.
        good=distance>=2
        z=scores[good][:,idx]
        mask=costs[good]!=255
        z=np.where(mask,np.clip(z,-60.,60.)*.12-5.*costs[good].astype(np.float32),-400.)
        scores[np.ix_(np.flatnonzero(good),idx)]=z
        return scores
