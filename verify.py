"""Compare regenerated numeric results to a frozen reference checkout."""
import json,sys
from pathlib import Path
import numpy as np
ref=Path(sys.argv[1])
for f in Path('weights').glob('*.npz'):
    with np.load(f) as a,np.load(ref/f) as b:
        assert a.files==b.files
        for k in a.files: np.testing.assert_array_equal(a[k],b[k])
for name in ['train','test','external']:
    f=Path('results')/(name+'.json')
    def stable(d):
        if name=='external':return d
        return [{k:v for k,v in row.items() if k!='seconds'} for row in d['rows']]
    assert stable(json.loads(f.read_text()))==stable(json.loads((ref/f).read_text())),name
print('Equal weights, witnesses, implementation metrics and external decisions')
