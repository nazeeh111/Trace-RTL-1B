"""Cache TinyLlama residuals and final feed-forward inputs for exact last-layer LoRA."""
import sys,sqlite3,json,resource,time,zlib,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collect import sha
from circuit import describe,IDS
from llama import *
import numpy as np

@torch.inference_mode()
def contexts(model,x):
    angles_=angles(x.size(1))
    z=x@model.embedding[IDS].float()
    for w in model.layers[:-1]:z=block(z,w,angles_)
    last=model.layers[-1]
    capture={}
    def hook(name,t):
        if name=='mlp.down_proj':capture['u']=t[:,-2:].contiguous()
        return 0
    z=block(z,last,angles_,hook)
    return z[:,-2:].contiguous(),capture['u']

def init_db(db,quant):
    db.execute('CREATE TABLE IF NOT EXISTS run(q8 integer, model text,code text)')
    db.execute('CREATE TABLE IF NOT EXISTS records(digest text primary key,seed int,split text,kind text,area real,slack real,features blob,base blob,ctx blob)')
    fp=sha(b''.join(Path(__file__).with_name(k).read_bytes() for k in ('llama.py','circuit.py')))
    row=db.execute('SELECT * FROM run').fetchone()
    if row is None:db.execute('INSERT INTO run VALUES(?,?,?)',(int(quant),REV,fp))
    elif tuple(row)!=(int(quant),REV,fp):raise ValueError('different backbone or tokenizer')
    db.commit()
def quantize(x):
    v=x.abs().amax(-1,keepdim=True).clamp_min(1e-12)/127
    return v.numpy().tobytes()+torch.round(x/v).to(torch.int8).numpy().tobytes()
def unpack(b):
    def chunk(s,n):
        scale=np.frombuffer(s[:8],np.float32).reshape(2,1)
        return np.frombuffer(s[8:],np.int8).reshape(2,n)*scale
    return chunk(b[:4104],2048),chunk(b[4104:],5632)
def encode(z,u):
    return quantize(z)+quantize(u)

def prepare(db,start,stop,seen):
    rd=sqlite3.connect(f'file:{db}?mode=ro',uri=True)
    for blob, in rd.execute('SELECT record FROM cases WHERE seed>=? AND seed<? ORDER BY seed',(start,stop)).fetchall():
        case=json.loads(zlib.decompress(blob))
        signatures=set()
        for score in case['scores']:
            if score['area']<=0:continue
            try:sig,feat,base=describe(score['pre'])
            except ValueError:continue
            key=sha(feat.tobytes())
            if key in signatures:continue
            signatures.add(key)
            digest=score['digest']
            if digest in seen:continue
            seen.add(digest)
            rec=(digest,case['seed'],case['split'],case['kind'],score['area'],score['slack'],feat.tobytes(),base.tobytes())
            yield sig,rec
    rd.close()

def accumulating(args,seen):
    # Read only committed labels. A monotone source watermark is safe here
    # because collect.py writes roots in sorted order after deduplication.
    if not args.stream:
        yield from prepare(args.source,0,args.stop,seen)
        return
    start=0
    waited=0.
    while start<args.stop:
        c=sqlite3.connect(f'file:{args.source}?mode=ro',uri=True)
        last=c.execute("select max(seed) from cases").fetchone()[0]
        c.close()
        if last is not None and last>=start:
            boundary=min(last+1,args.stop)
            yield from prepare(args.source,start,boundary,seen)
            start=boundary
            waited=0.
        elif waited>=args.stall:
            print("source stalled at",start,flush=True)
            return
        else:
            time.sleep(10)
            waited+=10.

def run(args):
    torch.set_num_threads(args.threads)
    db=sqlite3.connect(args.output)
    init_db(db,args.q8)
    seen=set(x for x, in db.execute('SELECT digest FROM records'))
    print('resume rows',len(seen),'mode',args.q8,flush=True)
    start=time.monotonic();proc=time.process_time()
    m=Backbone(args.folder,args.q8)
    last=time.monotonic()
    n=0;batch=[]
    for item in accumulating(args,seen):
        batch.append(item)
        if len(batch)==args.batch:
            z,u=contexts(m,torch.from_numpy(np.stack([t[0] for t in batch])))
            with db:db.executemany('INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?)',[rec+(encode(a,b),) for a,b,(_,rec) in zip(z,u,batch)])
            n+=len(batch)
            t=time.monotonic()
            print('seed',item[-1][1],'rows',n,'tok/s',round(16*len(batch)/(t-last),2),'wall',round(t-start,2),
                  'cpu',round(time.process_time()-proc,2),'rss_kib',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
            last=t;batch=[]
    if batch:
        z,u=contexts(m,torch.from_numpy(np.stack([t[0] for t in batch])))
        with db:db.executemany('INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?)',[rec+(encode(a,b),) for a,b,(_,rec) in zip(z,u,batch)])
    print('complete',n+len(batch),'wall',time.monotonic()-start,'cpu',time.process_time()-proc,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['folder','source','output']:p.add_argument(name,type=Path)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--stop',type=int,default=5400)
    p.add_argument('--q8',action='store_true')
    p.add_argument("--stream",action="store_true")
    p.add_argument("--stall",type=float,default=300.)
    run(p.parse_args())
