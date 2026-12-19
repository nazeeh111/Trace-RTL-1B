from pathlib import Path
import json,numpy as np
p=Path(__file__).resolve().parent
w=np.array(json.loads((p/'policy42.json').read_text())['weights'])
scale=np.max(abs(w))/127
q=np.rint(w/scale).astype(np.int8)
(p/'int8.json').write_text(json.dumps(dict(scale=scale,weights=q.tolist()))+'\n')
