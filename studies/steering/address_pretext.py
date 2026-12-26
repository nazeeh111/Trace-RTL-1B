"""Train a latent address writer on history-preserving augmentations.

The original parent is always in the training split. Its transformed
views are optional. A matched repetition baseline duplicates the same
parent once per transformation. The generator receives no search plan.
"""
from train_address import (Assembler,make_example,batches,measure,save,store_state,
         restore,read,write,table,sha,Path,np,torch,F,raw,check,source,config,
         identity,fetch,database,Counter,defaultdict)
from assembler import transport
from scramble import entries,cfg
import time
import argparse
import random
import resource


def fingerprint():
    return sha(Path(__file__).read_bytes()+Path(__file__).with_name('scramble.py').read_bytes()+identity().encode())


def populate(a,book,db):
    variants=database(a.extra,cfg(book,a.edits))
    groups=defaultdict(list)
    total=Counter()
    meta=[]
    def put(t,r,record):
        sample=make_example(t,r,a.teacher_mode)
        m=len(sample[2])
        groups[m].append((len(meta),sample))
        meta.append([record['hash'],r['graph'],t.digest()])
        total.update(sites=m*m,lessons=1)
    parents=[]
    for r in book['parts']['train'][:a.count]:
        parent=fetch(db,r)
        check(parent,'missing parent')
        t=table(r)
        put(t,parent,r)
        parents.append(parent)
    for i,j,record,t,q,order in entries(book,a.count,a.copies):
        lesson=fetch(variants,record)
        check(lesson,'missing augmentation '+str(i))
        check(t.digest()==book['parts']['train'][i]['hash']==record['parent'],'wrong split')
        source,instance=(t,parents[i]) if a.repeats else (q,lesson)
        put(source,instance,record)
        total.update(views=1)
    variants.close()
    return groups,dict(families=sorted({x['family'] for x in book['parts']['train'][:a.count]}),
                       counts=dict(total),digest=sha(raw(meta)))


def align(z,mask,labels):
    """Select the best uniform code polarity within each example.

    These are symmetries of the address decoding relation when the words
    are permuted with it. Mapped costs may still differ and are measured.
    """
    with torch.no_grad():
        m=z.size(-1)
        ids=labels[:,:,None]^torch.arange(m)
        terms=z.gather(2,ids)
        winner=(terms*mask[:,:,None]).sum(1).argmax(1)
        return labels^winner[:,None]


def loss(net,x,y,m,labels,value,weight,phase,pair):
    z,p,v,aux=net(x,y,m)
    ids=align(p,m,labels) if phase else labels
    def nll(scores):
        row=-scores.gather(2,ids[:,:,None]).squeeze(-1)
        return ((row*m).sum(1)/m.sum(1)*weight).mean()
    total=nll(p)
    for h in aux:total=total+.07*nll(h.log_softmax(-1))
    if pair>0:
        # Learn the induced neighborhood independently of absolute code
        # numbers. The original placement of a row is not a target.
        logits=net.link(y*net.inputs).permute(0,3,1,2)
        slot=transport(z.shape[-1])
        target=slot[:,ids[:,:,None],ids[:,None,:]].permute(1,0,2,3)
        alive=m[:,None,None,:]&m[:,None,:,None]
        target=target*alive
        amount=target.sum(-1,keepdim=True)
        normalized=target/amount.clamp_min(1.e-5)
        pred=logits.masked_fill(~alive,-1e5).log_softmax(-1)
        ce=-(normalized*pred).sum()/torch.count_nonzero(amount).clamp_min(1)
        total=total+pair*ce
    return total+.25*F.smooth_l1_loss(v,value,beta=.16)


def fit(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    tick=time.process_time()
    begin=time.monotonic()
    a.out.mkdir(exist_ok=True,parents=True)
    book=read(a.book)
    db=database(a.db,config(book,a.steps,a.teacher))
    training,meta=populate(a,book,db)
    dev=source(db,book,'selection',a.val,'best')
    db.close()
    net=Assembler(a.width,a.layers,a.blind)
    optimizer=torch.optim.AdamW(net.parameters(),lr=a.rate,weight_decay=.01)
    recipe=dict(revision=fingerprint(),training=meta,development=dev[2],network=net.cfg,
                parameters=sum(q.numel() for q in net.parameters()),
                **{k:getattr(a,k) for k in ('seed','width','layers','steps','teacher','edits',
                'copies','teacher_mode','count','repeats','phase','pair','rate','budget','epochs')})
    dest=lambda key:a.out/(key+'.safetensors')
    cp=a.out/'resume.pt'
    offset=previous=0.
    if cp.exists():
        data=torch.load(cp,weights_only=True,map_location='cpu')
        check(recipe==data['recipe'],'changed setup')
        net.load_state_dict(data['net'])
        optimizer.load_state_dict(data['opt'])
        book,params=data['report'],data['best']
        offset,previous=book['cpu'],book['wall']
    else:
        params=None
        book=dict(recipe=recipe,index=0,peak_kib=0,results=[],gpu_seconds=0,
                  initial=save(net,dest('initial'),dict(spec=recipe,epoch=0)))
    print('setup',meta['counts'],recipe['parameters'],flush=True)
    for epoch in range(len(book['results']),min(a.until or a.epochs,a.epochs)+1):
        net.train()
        losses=0.
        if epoch:
            for g in optimizer.param_groups:g['lr']=a.rate*(.25+.75*(1-(epoch-1)/a.epochs))
            for ids,x,y,m,z,v,w in batches(training,a.seed+epoch,a.budget):
                optimizer.zero_grad(set_to_none=True)
                obj=loss(net,x,y,m,z,v,w,a.phase,a.pair)
                obj.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                losses+=float(obj.detach())*len(ids)
        result,_=measure(net,dev,a.budget)
        result['loss']=losses/meta['counts']['lessons']
        if params is None or result['excess']<book['results'][book['index']]['excess']:
            book.update(index=epoch,best=save(net,dest('best'),dict(spec=recipe,epoch=epoch)))
            params={k:v.clone() for k,v in net.state_dict().items()}
        book['results'].append(result)
        book.update(cpu=time.process_time()-tick+offset,wall=time.monotonic()-begin+previous,
                    peak_kib=max(book['peak_kib'],resource.getrusage(0).ru_maxrss))
        store_state(cp,dict(recipe=recipe,report=book,best=params,net=net.state_dict(),opt=optimizer.state_dict()))
        print(epoch,result['cheaper'],result['new_cheaper'],round(result['excess'],5),
              round(result['retained'],5),round(result['raw'],5),round(book['cpu'],3),book['peak_kib'],flush=True)
    if len(book['results'])<=a.epochs:return
    book['final']=save(net,dest('final'),dict(spec=recipe,epoch=a.epochs))
    net,info=restore(dest('best'))
    book['int8']=save(net,dest('int8'),info['training'],True)
    # Use one circuit per batch for native dynamic quantization.
    book['quantized'],records=measure(restore(dest('int8'))[0],dev,1,True)
    write(a.out/'int8.json.gz',records)
    book.update(total_cpu=time.process_time()-tick+offset,total_wall=time.monotonic()-begin+previous)
    write(a.out/'report.json',book)
    print('selected',book['index'],book['int8'],book['quantized'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['book','db','extra','out']:p.add_argument(k,type=Path)
    for k in ['phase','repeats','blind']:p.add_argument('--'+k,action='store_true')
    p.add_argument('--teacher-mode',choices=['best','initial','shuffled'],default='best')
    for k,v in dict(seed=2371,width=32,layers=2,steps=96,teacher=217,edits=8,
                    copies=5,count=192,val=140,pair=.25,rate=.0018,budget=12288,epochs=18,until=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    fit(p.parse_args())
