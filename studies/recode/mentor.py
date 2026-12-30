"""Expose native search under the same contextual two-wire harness."""
import sys
from unittest.mock import patch
import trials

if __name__=='__main__':
    p=trials.options()
    p.add_argument('--mode',type=int,default=0)
    p.add_argument('--wide',action='store_true')
    p.set_defaults(prior='quantized')
    a=p.parse_args()
    if a.writer=='sweep':a.file=None
    if a.wide:
        trials.require(a.writer=='sweep','wide sweep only')
        sys.path.insert(0,str(trials.STUDIES/'grafts'))
        from wideclient import open_solver
        with patch.object(trials,'worker',open_solver):trials.run(a)
    else:
        del a.wide
        trials.run(a)
