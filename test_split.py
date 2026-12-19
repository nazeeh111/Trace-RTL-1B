import unittest
from split import *
class Split(unittest.TestCase):
    def test_bridge(self):
        rows=[dict(repo=r,family=f,path=p,license='MIT',sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest()) for r,f,p in [
            ('A','sum','example.v'),('B','other','example.v'),('B','diff','flow.py'),('C','diff','bench.py')]]
        out=partition(rows)
        self.assertEqual(len(out),3)
        self.assertEqual(len(set(r['split'] for r in out)),1)
        self.assertEqual(out,partition(rows[::-1]))
        rows[0]['license']='unknown'
        with self.assertRaises(ValueError):partition(rows)
