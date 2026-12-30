"""One measured circuit can revise forecasts for unmeasured alternatives.

This inference module consumes only graph features, safe checkpoints and
a single observed area and timing report. It never opens a data ledger.
Use the same first report for all conditional methods in a paired test.
"""
from switch_model import (Path,sha,raw,require,torch,np,math,features,SEEDS,PRIOR,SIGMA,
                          read,code as model_code)
from ballot import advisors,Jurors,Forecast,reported,code as voting
from collections import defaultdict


NETWORKS=('counter','exchange','pair_linear')
REVISIONS=NETWORKS+('hidden','reversed')
COMPONENTS=('joint','policy','scramble','ensemble','linear','kernel','statistics','blend','size','cover')


def code():return sha(Path(__file__).read_bytes()+(model_code()+voting()).encode())


def suite(path):
    files=[]
    for k in PRIOR:files.append((k,path/(k+'.safetensors')))
    for name in ('joint','policy','scramble'):
        for seed in (5171,6513,3571):files.append((name,path/(name+'-'+str(seed)+'.safetensors')))
    for name in ('policy-5171','linear','kernel','aig'):
        files.append(('ensemble',path/(name+'.safetensors')))
    return advisors(files)


def load_switch(folder,hashes,names=NETWORKS):
    nets,identities=defaultdict(list),defaultdict(list)
    for k in names:
        for seed in ((0,) if k=='pair_linear' else SEEDS):
            fn=folder/(k.replace('_','-')+'-'+str(seed)+'.safetensors')
            m,meta=read(fn)
            require(meta['data']['method']==k and meta['data']['seed']==seed
                and all(hashes[name]==[h] for name,h in meta['data']['priors'].items()),'wrong fold model')
            nets[k].append(m)
            identities[k].append(sha(fn.read_bytes()))
    return dict(nets),dict(identities)


def recommend(forecast,anchor,report):
    gain,p=forecast.improvement([(anchor,report)],True)
    available=[j for j in range(len(gain)) if j!=anchor]
    return min(available,key=lambda j:(-round(gain[j],10),-p[j],forecast.mean[j,0],j))


class Revised:
    def __init__(self,field,voter,models):
        self.voter=voter
        self.models=models
        priors=np.stack([voter.pred[k].mean for k in PRIOR],axis=1)
        sigma=np.stack([voter.pred[k].std for k in PRIOR],axis=1)
        graphs=[field.graph[h] for h in voter.keys]
        features_,center=features(voter.rawdata,priors,graphs)
        self.x=torch.from_numpy(features_)
        self.mean=Forecast(center.astype(float),np.sqrt(np.mean(sigma**2,1)+priors.var(1))).check()
        self.kernel=voter.kernel

    def signature(self):
        return sha(self.x.numpy().astype('<f4').tobytes()+self.mean.mean.astype('<f8').tobytes()+
                   self.voter.signature().encode())

    def starting(self,k):
        return self.mean if k=='average' or k in REVISIONS else self.voter.pred[k]

    def start(self,k):
        return self.starting(k).choose(self.kernel,[],self.voter.all)[0]

    @torch.no_grad()
    def forecasts(self,j,value,methods):
        """Condition only on the one report explicitly given to this call."""
        r=reported(value)
        require(r and all(math.isfinite(x) and x>0 for x in r),'invalid measurement')
        e=torch.tensor((np.log(r)-self.mean.mean[j])/np.array(SIGMA),dtype=torch.float32)
        outputs={}
        for k in methods:
            if k not in REVISIONS:
                outputs[k]=self.starting(k).conditional(self.kernel,[(j,r)])
                continue
            key='counter' if k in ('reversed','hidden') else k
            mode={'reversed':-1.,'hidden':0.}.get(k,1.)
            values=[m(self.x[j],e,mode) for m in self.models[key]]
            means,logs=[torch.stack(v).double().numpy() for v in zip(*values,strict=True)]
            center=self.mean.mean+means.mean(0)*SIGMA
            std=np.sqrt(np.mean(np.exp(2*logs),0)+means.var(0))*SIGMA
            outputs[k]=Forecast(center,std).check()
        return outputs


def second(field,voter,models,anchor,report):
    """Return the selected graph key for a single observed anchor key."""
    learner=Revised(field,voter,models)
    j=voter.keys.index(anchor)
    forecast=learner.forecasts(j,report,['counter'])['counter']
    return voter.keys[recommend(forecast,j,reported(report))]

