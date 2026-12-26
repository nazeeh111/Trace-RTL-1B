"""Same local API with preemption inside a Python proposal."""
import sys
from bounded import guard, PANEL
sys.path.insert(0,str(PANEL))
import local
from lock import PROPOSAL_CPU
from proof import cpu
from models import Models
import resynthesis


def export(*args,**options):
    from unittest.mock import patch
    with patch.object(Models,'propose',guard(Models.propose,cpu,PROPOSAL_CPU)), \
         patch.object(resynthesis,'propose',guard(resynthesis.propose,cpu,PROPOSAL_CPU)):
        return local.export(*args,**options)


replay=local.replay

if __name__=='__main__':
    import runpy
    for target in (Models,resynthesis):
        target.propose=guard(target.propose,cpu,PROPOSAL_CPU)
    runpy.run_path(str(PANEL/'local.py'),run_name='__main__')
