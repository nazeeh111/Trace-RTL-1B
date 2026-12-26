"""Attach completed lifetime targets to the original training records.

The four-gate overlay tool already binds rows to network observations,
source hashes, shard assignment and split. Reuse the identical encoder
with the lifetime reader and a distinct label version. Never mix the
two caches. Roots needing fewer than two instructions are not training
targets for this objective.
"""
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import argparse
import overlay
import exhaust


@contextmanager
def lifetime_labels():
    with patch.multiple(overlay,root_code=exhaust.code,unpack=exhaust.unpack):
        yield


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for f in ('source','roots','out'):p.add_argument(f,type=Path)
    p.add_argument('--index',type=Path,default=overlay.INDEX)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--partial',action='store_true')
    with lifetime_labels():
        overlay.build(p.parse_args())
