"""Plug the trained cofactor policy into the same last-use beam trials."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"expert"))
import trajectories
from faces import load,Policy,check,Path,version,sha
from unittest.mock import patch

base=trajectories.base
original=base.build


def build(spec):
    if not spec.startswith('face@'):return original(spec)
    name=Path(spec.split('@',1)[1])
    net,info=load(name)
    guide=Policy(net)
    guide.model=net
    guide.name='face'
    return guide,dict(policy='face',version=version(),wrapper=sha(Path(__file__).read_bytes()),
                       weight=sha(name.read_bytes()),precision=info['precision'])


if __name__=='__main__':
    with patch.object(base,'build',build):trajectories.main()
