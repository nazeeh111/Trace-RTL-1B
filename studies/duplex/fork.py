"""Learn complete two-output DAGs with prefix counterexamples.

A control setting rejected on either output invalidates the whole
setting. A witness index labels one incompatible instruction for each
alternative reference. The unmasked network must still decide when to
create a gate, stop expanding a branch or share a node across outputs.
"""
from projection import (Path,np,sha,raw,json,require,read,restore,unpack,pack,assignments,
          training,Program,truth,Spectrum,Instantiated,validate,torch,cpu,resource,Counter,
          argparse,challenge,CELLS,PIN_LIMIT,code as interpreter,Machine,STEPS,START,END,NT,META,
          BLOCK,PIN,WIRE,NODE,ARGS,alphabet,decode,outcome_set,stream,condition,open_net,
          time,read_corpus,nn,F,Scribe,describe,math,os,save_file,safe_open,FEES,frontier,
          tasks,io,zlib,sqlite3)


def code():return sha(Path(__file__).read_bytes()+interpreter().encode())


VIEWS=('root','mask','count','first','rolled')


def evidence(hits,required):
    """A concrete violation in the language of requested operations.

    The least-index violated instruction at this reference has no
    compatible binding even with unrestricted future truth tables.
    An empty mask also represents a syntactically unavailable token.
    """
    require(hits.dtype==required.dtype==np.uint32 and hits.ndim==3
            and required.shape==(len(hits),) and (required>0).all(),'evidence')
    gaps=(~hits)&required[:,None,None]
    bit=gaps&(-gaps)
    first=np.where(gaps,np.bitwise_count(bit-np.uint32(1))+1,0)
    return np.stack((first,np.bitwise_count(gaps),np.bitwise_count(hits)),axis=-1)


class Writer(Scribe):
    def __init__(self,profiles,width,depth,view):
        super().__init__(profiles,width,depth)
        require(view in VIEWS and profiles<=32,'evidence size')
        self.spec=dict(self.spec,view=view)
        self.witness=nn.Embedding(profiles+1,4)
        self.projection=nn.Sequential(nn.Linear(NT*7,width),nn.SiLU(),nn.Linear(width,width))
        self.readout=nn.Linear(width,NT)
        # All views produce the same initial logits, including when
        # continuing from a model trained before inverse masks existed.
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self,previous,context,intent,facts,hidden=None):
        view=self.spec['view']
        if view=='rolled':facts=facts.roll(1,0)
        ids=facts[...,0].long()
        which=self.witness(ids)
        if view not in ('first','rolled'):which=which*0.
        numbers=facts[...,1:].float()*.1
        if view in ('mask','root'):numbers=numbers*0.
        ok=(ids==0).float().unsqueeze(-1)
        h=self.projection(torch.cat((ok,numbers,which),-1).flatten(-2))
        if view=='root':h=h*0.
        parent=self.parents(context[:,:,1].long())
        coords=context.index_select(-1,self.index).float()/self.scale
        seq=self.read(previous)+self.coordinates(torch.cat((coords,parent),-1))
        z=seq+self.intent(intent)[:,None,:]+h
        y,tail=self.core(z,hidden)
        return self.output(y)+self.readout(h),self.estimate(y),tail


def dump(net,path,info,quant=False):
    params={}
    for key,v in net.state_dict().items():
        if quant and v.ndim==2:
            scale=v.abs().amax(1,keepdim=True).clamp_min(1.e-9)/127.
            params[key+'.unit']=scale
            v=(v/scale).round().clamp(-127,127).to(torch.int8)
        params[key]=v
    receipt=dict(architecture=net.spec,source=code(),info=info,parameters=describe(net),
              precision='int8' if quant else 'fp32',tokens=alphabet())
    tmp=path.with_suffix('.tmp')
    save_file(params,str(tmp),metadata={'trace':raw(receipt).decode()})
    os.replace(tmp,path)
    return sha(path.read_bytes())


def load(file):
    with safe_open(str(file),framework='pt',device='cpu') as f:
        rec=json.loads(f.metadata()['trace'])
        require(rec['source']==code() and rec['tokens']==alphabet() and
                rec['precision'] in ('int8','fp32'),'unrecognized decoder')
        net=Writer(**rec['architecture'])
        values={}
        keys=set()
        for name,ref in net.state_dict().items():
            q=f.get_tensor(name)
            keys.add(name)
            if ref.ndim==2 and rec['precision']=='int8':
                keys.add(name+'.unit')
                step=f.get_tensor(name+'.unit')
                require(q.dtype==torch.int8 and step.dtype==torch.float32 and
                        step.shape==(q.size(0),1) and (step>0).all(),'quantization')
                q=q.float()*step
            require(q.shape==ref.shape and q.dtype==ref.dtype and torch.isfinite(q).all(),'corrupted tensor')
            if name in ('scale','index'):require(torch.equal(q,ref),'changed normalization')
            values[name]=q
        require(set(f.keys())==keys and rec['parameters']==describe(net),'unexpected tensors')
        net.load_state_dict(values)
    return net.eval(),rec


class Data:
    def __init__(self,a):
        (self.x,self.s,self.z,self.y),self.train,self.dev,meta=read_corpus(a.corpus,a.limit)
        self.mode=meta['modes']
        db=sqlite3.connect(a.data.resolve().as_uri()+'?mode=ro',uri=True)
        cfg=json.loads(db.execute('select spec from meta').fetchone()[0])
        require(cfg['corpus']==sha(a.corpus.read_bytes()) and cfg['code']==interpreter()
            and cfg['domain']==self.mode and cfg['tokens']==alphabet() and cfg['n']==len(self.x),'data binding')
        n=(self.x.numpy()!=END).sum(1)
        self.start=np.r_[0,np.cumsum(n)]
        self.hits=np.zeros((self.start[-1]+1,NT),np.uint32)
        pos=0
        digests=[]
        for i,m,digest,v in db.execute('select i,rows,sha,v from data order by i'):
            decoded=zlib.decompress(v)
            require(i==pos and sha(decoded)==digest,'training traces')
            digests.append(digest)
            at=slice(self.start[pos],self.start[pos+m])
            self.hits[at]=np.frombuffer(decoded,'<u4').reshape(-1,NT)
            pos+=m
        require(pos==len(n),'incomplete training data')
        self.identity=sha(raw([cfg,digests]))
        self.corpus=cfg['corpus']
        db.close()

    def stream(self,ids,a,k):
        rnd=torch.Generator().manual_seed(a.seed+3691*k)
        order=ids.index_select(0,torch.randperm(len(ids),generator=rnd))
        for j in range(0,len(ids),a.batch):
            q=order[j:j+a.batch]
            rows=self.x.index_select(0,q)
            n=int((rows!=END).sum(1).max())
            y=rows[:,:n].long()
            prev=F.pad(y[:,:-1],(1,0),value=START)
            state=self.s.index_select(0,q)[:,:n]
            desired=self.z.index_select(0,q)
            tags=self.y.index_select(0,q)
            if k:
                usable=torch.rand(desired.shape,generator=rnd)
                level=.45*torch.rand((len(q),1),generator=rnd).square()
                target=desired*(usable>level)
                zero=target.sum(1)==0
                target[zero]=desired[zero]
            else:target=desired
            intent=condition(target,tags[:,0],tags[:,1],tags[:,6])
            wanted=tasks(target.numpy()).astype(np.uint32)
            indices=self.start[q.numpy(),None]+np.arange(n)
            indices[y.numpy()==END]=-1
            facts=evidence(self.hits[indices],wanted)
            yield prev,state,intent,torch.from_numpy(facts),y,desired


def evaluate(net,batches,opt=None,avoid=0.):
    net.train(opt is not None)
    total=count=loss=match=correct=impossible=illegal=0
    with torch.set_grad_enabled(opt is not None):
        for prev,ctx,cond,facts,y,desired in batches:
            if opt is not None:opt.zero_grad(set_to_none=True)
            p,probes,_=net(prev,ctx,cond,facts)
            live=y!=END
            n=int(live.sum())
            main=F.cross_entropy(p.flatten(0,1),y.flatten(),ignore_index=END,reduction='sum')
            bad=facts[:,:,:,0]!=0
            if opt is not None:
                vec=probes[torch.arange(len(y)),live.sum(1)-1]
                reach=F.binary_cross_entropy_with_logits(vec,desired.float())
                obj=main/n+.15*reach
                if avoid:
                    # Penalty on probability assigned to infeasible prefixes.
                    blocked=p.masked_fill(bad,-1.e4)
                    ok=p.logsumexp(-1)-blocked.logsumexp(-1)
                    obj=obj+avoid*ok[live].mean()
                obj.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.25,error_if_nonfinite=True)
                opt.step()
            tokens=p.detach().argmax(-1)
            hits=tokens==y
            total+=len(y);count+=n
            match+=int((hits|~live).all(1).sum())
            correct+=int((hits&live).sum())
            illegal+=int((bad.gather(-1,tokens.unsqueeze(-1)).squeeze(-1)&live).sum())
            loss+=float(main.detach())
    return dict(n=total,tokens=count,bits=round(loss/math.log(2)/count,7),
             token_hits=correct,exact=match,impossible_argmax=illegal)


def setup(a,data):
    torch.manual_seed(a.seed)
    parent=None
    if a.parent:
        base,prior=open_net(a.parent)
        setting=prior['info']['recipe']
        require(setting['corpus']==data.corpus and setting['modes']==data.mode and
                setting['config']['mode']=='full','different pretraining')
        net=Writer(**base.spec,view=a.view)
        unexpected=net.load_state_dict(base.state_dict(),strict=False)
        require(not unexpected.unexpected_keys and all(k.split('.')[0] in
                    ('witness','projection','readout') for k in unexpected.missing_keys),'parent parameters')
        parent=sha(a.parent.read_bytes())
    else:net=Writer(len(data.mode),a.width,a.depth,a.view)
    return net,dict(architecture=net.spec,parameters=describe(net),parent=parent,source=code(),
               corpus=data.corpus,data=data.identity,modes=data.mode,
               train={k:getattr(a,k) for k in ('seed','batch','epochs','lr','limit','avoid')})


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.process_time()
    require(a.epochs>0 and a.batch>=1 and a.lr>0 and a.avoid>=0,'training options')
    data=Data(a)
    net,how=setup(a,data)
    print('configuration',sha(raw(how)),how,len(data.train),len(data.dev),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.008,foreach=False)
    file=a.out/'resume.pt'
    a.out.mkdir(exist_ok=True,parents=True)
    record=dict(config=how,weights={},history=[])
    def export(name,n):
        for quant in (False,True):
            dst=a.out/(name+('.int8' if quant else '')+'.safetensors')
            record['weights'][dst.name]=dump(net,dst,dict(setup=how,epoch=n),quant)
            trial,info=load(dst)
            require(info['parameters']==how['parameters'],'inventory')
            if not quant:
                require(all(torch.equal(v,trial.state_dict()[k]) for k,v in net.state_dict().items()),
                        'serialization')
    def val(model):return evaluate(model,data.stream(data.dev,a,0))
    if file.exists():
        prev=torch.load(file,weights_only=True,map_location='cpu')
        record=prev['record']
        require(how==record['config'],'continuation')
        net.load_state_dict(prev['net'])
        opt.load_state_dict(prev['opt'])
        print('recovered',len(record['history']),flush=True)
    else:
        export('initial',0)
        record['initial']=val(net)
        print('initial',record['initial'],round(time.process_time()-start,3),flush=True)
    best=min((e['valid']['bits'] for e in record['history']),default=math.inf)
    for k in range(len(record['history'])+1,a.epochs+1):
        for group in opt.param_groups:
            group['lr']=a.lr*(.15+.85*math.cos(math.pi*(k-1)/(2.*a.epochs))**2)
        t=time.process_time();wall=time.monotonic()
        train=evaluate(net,data.stream(data.train,a,k),opt,avoid=a.avoid)
        cpu=time.process_time()-t
        elapsed=time.monotonic()-wall
        valid=val(net)
        notes=dict(epoch=k,train=train,valid=valid,cpu=cpu,wall=elapsed,
                epoch_cpu=time.process_time()-t,epoch_wall=time.monotonic()-wall,
                peak_kib=resource.getrusage(0).ru_maxrss)
        record['history'].append(notes)
        if valid['bits']<best:
            record['selected']=k
            export('selected',k)
            best=valid['bits']
        if k in (1,4,8,16) and k<a.epochs:export('step'+str(k),k)
        tmp=file.with_suffix('.tmp')
        torch.save(dict(record=record,net=net.state_dict(),opt=opt.state_dict()),tmp)
        os.replace(tmp,file)
        print(k,train['bits'],valid,round(train['tokens']/cpu),round(train['tokens']/elapsed),
              round(notes['epoch_cpu'],3),notes['peak_kib'],flush=True)
        if a.pause==k:return
    export('final',a.epochs)
    record['quantized']=val(load(a.out/'selected.int8.safetensors')[0])
    record['cpu']=sum(r['epoch_cpu'] for r in record['history'])
    record['max_kib']=max(r['peak_kib'] for r in record['history'])
    (a.out/'metrics.json').write_bytes(raw(record)+b'\n')
    print('selected',record['selected'],record['quantized'],round(record['cpu'],3),record['max_kib'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('corpus','data','out'):p.add_argument(key,type=Path)
    p.add_argument('--parent',type=Path)
    p.add_argument('--view',choices=VIEWS,default='first')
    for key,val in dict(width=112,depth=2,seed=7123,batch=160,lr=.0017,epochs=12,
                        pause=0,limit=0,avoid=0.).items():
        p.add_argument('--'+key,type=type(val),default=val)
    run(p.parse_args())

