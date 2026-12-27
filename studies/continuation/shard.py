"""Run an explicit range of whole blocks from the frozen action bank.

This wrapper only slices the stream feeding the ordinary worker. End is
exclusive. Validate the complete union with feedback_bank.py --audit.
"""
import argparse
from itertools import islice
from unittest.mock import patch
from pathlib import Path
import feedback_bank as bank


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','oracle','bank','joint','out'):p.add_argument(key,type=Path)
    for key in ('start','end'):p.add_argument(key,type=int)
    for key,value in dict(limit=61976,lanes=1,lane=0).items():
        p.add_argument('--'+key,type=int,default=value)
    a=p.parse_args()
    bank.check(0<=a.start<a.end,'shard bounds')
    a.until=-1
    a.audit=False
    stream=bank.reader

    def portion(*args):
        count=0
        for item in islice(stream(*args),a.start,a.end):
            count+=1
            yield item
        bank.check(count==a.end-a.start,'unavailable shard')

    print('shard',a.start,a.end,a.lane,a.lanes)
    with patch.object(bank,'reader',portion):
        bank.main(a)


if __name__=='__main__':main()
