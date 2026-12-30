"""Experimental paired placement and routing labels for decoder training.

This uses the same full-RTL mapping flow for every point in one cube,
fresh remapping from RTL, identical floorplan side and guarded repair.
Separate from the AIG measurements. Never used as permission to ship.
"""
from crossing import (Path,torch,read,training,db_open,fetch,sha,raw,cpu,require,np,unpack,Domain,layout,
                      json,zlib,Instantiated,validate,make,code as parent,stamp,Counter,argparse)
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cascade'))
from routes import result_db,environment,run,approved,verilog,side,code as layout_code


def code():return sha(Path(__file__).read_bytes()+(parent()+layout_code()).encode())


def restore_words(src,r,which):
    row,v,allowed=src
    w=row['width']
    require(row['digest']==r['parent'] and w==r['width'] and r['draws'][0]['keys'][0]==allowed[0].hex(),
            'changed origin')
    policies={(k,name):d for k,name,d in r['policies']}
    q=r['draws'][which]
    by={}
    pool={}
    for vertex in q['vertices']:
        a,b,c=vertex['address']
        token=q['keys'][a]
        key=bytes.fromhex(token)
        policy=policies[token,q['decoder'][b]]
        instance=Instantiated.checked(v,unpack(key),policy['plan'])
        pos=vertex['position']
        g=make(key,v,policy['plan'],w,pos,q['encoding'],q['style'])
        h=sha(g.binary())
        require(vertex['graph']==h and vertex['fee']==policy['charge'],'changed program')
        by[4*a+2*b+c]=h
        pool[h]=g
    require(set(by)==set(range(8)),'incomplete factorial')
    validate(v,w,pool)
    return by,pool


def measure(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d=db_open(a.data)
    setup=json.loads(d.execute('select config from header').fetchone()[0])
    require(setup['code']==parent() and setup['data']==sha(raw(read(a.book))) and setup['tools']==stamp(),
            'training graph bindings')
    db=result_db(a.out,dict(study=setup,version=code(),draw=a.draw,
          platform=environment(a.platform) if a.platform else None))
    training_rows=training(a.src,a.book,max(a.rows)+1)
    total=Counter()
    for i in a.rows:
        src=training_rows[i]
        key=src[0]['digest'],'train',i
        rec=fetch(d,key)
        require(rec,'unavailable measurements')
        ids,graphs=restore_words(src,rec,a.draw)
        origin=graphs[ids[0]]
        print('row',i,'codes',len(graphs),'side',side(origin),'input',ids[0],flush=True)
        for trial in range(a.repeats):
            for j in (0,1,4,5,2,3,6,7):
                h=ids[j]
                pkey=key[0],h,trial
                cached=db.execute('select payload from vertices where parent=? and graph=? and trial=?',pkey).fetchone()
                if cached:r=json.loads(zlib.decompress(cached[0]))
                else:
                    r=run(origin,graphs[h],a.platform)
                    with db:db.execute('insert into vertices values(?,?,?,?)',(*pkey,zlib.compress(raw(r))))
                    total.update(cpu=r['cpu'],new=1)
                require(r['source']==ids[0] and r['graph']==h and r['side']==side(origin)
                       and r['candidate']==sha(verilog(graphs[h])) and r['spec']==sha(verilog(origin)),
                       'different experiment')
                q=r.get('physical',{})
                m=r.get('result_impl',{})
                print(i,j,trial,r['verified'],m.get('area'),m.get('slack'),approved(r),q.get('area'),
                      q.get('slack'),r['cpu'],r.get('reason') or q.get('error',''),flush=True)
    print('complete',dict(total),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','data','out'):p.add_argument(k,type=Path)
    p.add_argument('--platform',type=Path)
    p.add_argument('--rows',nargs='+',type=int,required=True)
    p.add_argument('--draw',type=int,default=0)
    p.add_argument('--repeats',type=int,default=1,choices=[1,2])
    measure(p.parse_args())

