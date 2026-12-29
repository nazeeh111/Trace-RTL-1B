"""Fit attention and a joint gate and last-use head while preserving every FFN.

Example: python3 shared.py view.sqlite output --epochs 5
The input is derived from complete programs, never from the named CPU panel.
Run samples.py once to create the expendable cache.
"""
from decision import (scratch,criterion,dump,load,parameters,version,stats,sizes,torch,
                  weights,INDEX,BASE,file_sha,Path,sha,raw,json,check,Counter)
from samples import (time,sqlite3,parse,defaultdict,resource,random,fingerprint,argparse)
import math


def code():return sha(Path(__file__).read_bytes()+(version()+fingerprint()).encode())


class Dataset:
    def __init__(self,a):
        db=self.db=sqlite3.connect(a.data.resolve().as_uri()+'?mode=ro',uri=True)
        self.cfg=json.loads(db.execute('select tag from settings').fetchone()[0])
        source=self.cfg['source']
        check(self.cfg['preprocess']==fingerprint() and source['index']==file_sha(INDEX),'data version')
        self.fit=a.fit or source['fit']
        self.end=source['end']
        chunk=source['chunk']
        check(0<self.fit<=source['fit'] and self.fit%chunk==0,'fit size')
        self.train=list(range(0,self.fit,chunk))
        self.valid=list(range(source['fit'],self.end,chunk))[:a.valid or None]
        if a.smoke:self.valid=self.train[-2:]; self.train=self.train[:-2]
        ready={i for i, in db.execute('select i from ready')}
        check(set(self.train+self.valid)<=ready,'feature cache incomplete')
        self.rows={}
        for i in self.train+self.valid:
            self.rows[i]=db.execute('select n,m,h from samples where i=? order by n',(i,)).fetchall()
            check(bool(self.rows[i]),'missing chunk')
        self.sig=sha(raw([self.cfg,self.train,self.valid,self.rows]))

    def batches(self,training,a,rng):
        indices=(self.train if training else self.valid).copy()
        if training:rng.shuffle(indices)
        for start in range(0,len(indices),a.mix):
            pending=defaultdict(list)
            for i in indices[start:start+a.mix]:
                for n,m,tag in self.rows[i]:
                    data=self.db.execute('select x from samples where i=? and n=?',(i,n)).fetchone()[0]
                    check(sha(data)==tag,'view checksum')
                    pending[n].append(parse(n,m,data))
            groups=[]
            for n,parts in sorted(pending.items()):
                w=[torch.cat(rows) for rows in zip(*parts,strict=True)]
                count=len(w[0])
                order=list(range(count))
                if training:rng.shuffle(order)
                step=min(a.batch,max(1,a.gates//(5*n*(n-1)//2)))
                for j in range(0,count,step):
                    groups.append((n,w,torch.tensor(order[j:j+step])))
            if training:rng.shuffle(groups)
            for n,w,idx in groups:yield n,[v[idx] for v in w]


def epoch(a,model,opt,ds,j):
    start=time.process_time()
    rng=random.Random(a.seed*3721+j)
    res=Counter()
    model.train(opt is not None)
    with torch.set_grad_enabled(opt is not None):
        for n,b in ds.batches(opt is not None,a,rng):
            loss,q=criterion(model,n,b,a.uniform,a.root,a.value)
            check(math.isfinite(q['loss']),'loss')
            if opt:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            res.update(q)
            res['updates']+=1
            if opt and (res['updates']==2 or res['updates']%384==0):
                res['cpu']=time.process_time()-start
                print('step',j,res['updates'],res['states'],stats(res),resource.getrusage(0).ru_maxrss,flush=True)
    res['cpu']=time.process_time()-start
    return res


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    data=Dataset(a)
    conf={k:v for k,v in vars(a).items() if k not in ('data','out','until')}
    cfg=dict(code=code(),samples=data.sig,ancestor=file_sha(BASE/'base.safetensors'),**conf)
    model=scratch(a.readout)
    body,head=[],[]
    locked=set(parameters(model))
    for name,v in model.named_parameters():
        if name in locked:v.requires_grad_(False)
        elif name.split('.')[0] in ('cause','obligations','wire','price','keep','gate','mult'):head.append(v)
        else:body.append(v)
    check(len(locked)>0 and body and head,'optimizer groups')
    opt=torch.optim.AdamW([dict(params=body,lr=a.lr),dict(params=head,lr=a.fast)],weight_decay=.01)
    a.out.mkdir(parents=True,exist_ok=True)
    print(sha(raw(cfg)),sizes(model,1216),[len(data.train),len(data.valid)],flush=True)
    hist=[]
    best=-1.
    resume=a.out/'state.pt'
    if resume.exists():
        s=torch.load(resume,map_location='cpu',weights_only=True)
        check(s['config']==cfg,'checkpoint identity')
        model.load_state_dict(s['model'])
        opt.load_state_dict(s['optimizer'])
        hist,best=s['history'],s['selection']
        print('resume',len(hist),best)
    else:
        dump(a.out/'initial.safetensors',model,cfg)
    for i in range(len(hist),min(a.until or a.epochs,a.epochs)):
        factor=.3+.7*(1+math.cos(math.pi*i/a.epochs))/2
        for g,lr in zip(opt.param_groups,[a.lr,a.fast],strict=True):g['lr']=lr*factor
        fit=epoch(a,model,opt,data,i)
        val=epoch(a,model,None,data,i)
        score=val['hits']/val['states']+.2*val['early']/max(1,val['first'])
        hist.append(dict(epoch=i,fit=dict(fit),valid=dict(val),max_rss_kib=resource.getrusage(0).ru_maxrss))
        if score>best:
            best=score
            training=dict(recipe=cfg,epoch=i)
            fp=dump(a.out/'base.safetensors',model,training)
            q=dump(a.out/'bytes.safetensors',model,training,True)
            check(load(a.out/'bytes.safetensors')[1]['training']==training,'reload')
            print('selected',i,fp,q)
        payload=dict(config=cfg,model=model.state_dict(),optimizer=opt.state_dict(),history=hist,selection=best)
        torch.save(payload,resume.with_suffix('.tmp'))
        resume.with_suffix('.tmp').replace(resume)
        (a.out/'metrics.json').write_bytes(raw(dict(config=cfg,history=hist,best=best))+b'\n')
        print('epoch',i,stats(fit),stats(val),best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--smoke',action='store_true',help='small diagnostic only, never export as a policy')
    for k,v in dict(epochs=6,readout=40,fit=0,valid=0,batch=160,gates=7400,
         mix=4,seed=30177,lr=.00013,fast=.0025,uniform=.23,root=1.55,value=.24,until=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
