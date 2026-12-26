"""Regression tests for the extra scalar support check, isolated from the lock."""
import sys
import random
from types import SimpleNamespace
from repair import check_support, bounded

sys.path.insert(0,str(bounded.PANEL))
import proof
import models
from scalar_bridge import lift, supported


def determinate(task):
    labels={}
    for j in range(task.care.bit_length()):
        if not (task.care>>j)&1:continue
        row=tuple((p>>j)&1 for p in task.leaves)
        y=(task.target>>j)&1
        if labels.setdefault(row,y)!=y:return False
    return True


def test():
    trial=check_support(lift,supported)
    rng=random.Random(5468)
    compatible=conflict=0
    for n in (4,8,9,12,14):
        for i in range(40):
            # Two rows with identical retained leaves. Change one target
            # bit while varying which rows carry a requirement.
            cols=tuple((rng.getrandbits(255)<<2)&((1<<256)-1) for _ in range(n))
            y=cols[0]^cols[1]
            target=y^(1 if i%2 else 0)
            care=(rng.getrandbits(256)|3) if i%5 else ((1<<256)-2)
            case=SimpleNamespace(leaves=cols,target=target,care=care,budget=4)
            valid=determinate(case)
            assert supported(cols,care,target&care)==valid
            for mode in ('copy','zero','free'):
                if valid:
                    original=lift(case,mode)
                    answer=trial(case,mode)
                    assert original==answer
                    compatible+=1
                else:
                    assert trial(case,mode) is None
                    if n>8:assert lift(case,mode) is not None
                    conflict+=1
    print(compatible,'consistent projections preserved,',conflict,'contradictions skipped')


if __name__=='__main__':test()
