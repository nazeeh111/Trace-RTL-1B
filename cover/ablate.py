"""Tune a scalar fanout exponent on the same ten validation graphs."""
from train import *
def scalar(alpha):
    v=np.zeros(132)
    v[6]=1
    v[120]=1-alpha
    return v
if __name__=='__main__':
    graphs=list(dataset())[32:]
    base=[g.solve(scalar(1),2)[0] for g in graphs]
    def metric(w):
        return float(np.mean([g.solve(w,2)[0]/b for g,b in zip(graphs,base)]))
    losses=[(metric(scalar(i/20)),i/20) for i in range(41)]
    best=min(losses)[1]
    cfg={'weights':scalar(best).tolist(),'exponent':best,'validation':losses}
    Path(__file__).with_name('scalar.json').write_text(json.dumps(cfg)+'\n')
    print(min(losses))
