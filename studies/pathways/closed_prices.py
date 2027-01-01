"""Map every sealed complete candidate. Never expose mapped outcomes to inference.

Check default opcodes and every operand combination again. Remeasure the
baseline independently. Group unrelated graphs for tool startup only.
On batch failure retry separate smaller groups. A failed individual graph
is ineligible under every policy and remains in the denominator.
"""
import closed_petition as pet
from closed_petition import (tree,Path,check,raw,sha,Counter,freeze,json,cpu,resource,N,
                              BLOCK,dump,load,enc,argparse,plan)
from map_cost import stamp
import time


def code():
    return sha(Path(__file__).read_bytes()+(pet.code()+stamp()).encode())


def measure(graphs,size):
    result={}
    failures={}
    def attempt(keys):
        local={k:graphs[k] for k in keys}
        try:
            found=enc.prices(local,size)
            check(set(found)==set(local),'incomplete implementation')
            result.update(found)
        except Exception as err:
            if len(keys)==1:
                key,=keys
                failures[key]=dict(kind=type(err).__name__,message_hash=sha(str(err).encode()))
                result[key]=[0.,-101.,None]
            else:
                n=len(keys)//2
                attempt(keys[:n])
                attempt(keys[n:])
    keys=sorted(graphs)
    for i in range(0,len(keys),size):attempt(keys[i:i+size])
    return result,failures


def exact(prices,candidates):
    chosen=[]
    keys=set()
    for r in candidates:
        row=[]
        for c in r['cells']:
            k=c['graph']
            if k is None:
                row.append([0.,2.,None])
                continue
            keys.add(k)
            area,slack,h=prices[k]
            check((area==0. and slack==-101. and h is None)
                  or (0.<area<2000 and -100.<slack<=2. and len(h)==64),'unrecognized price')
            row.append([area,slack,h])
        chosen.append(row)
    check(set(prices)==keys,'unexpected price key')
    return chosen


def filename(directory,fold,index):
    return directory/f'{fold}-{index:04d}.json.gz'


def record(directory,fold,index,block):
    result,digest=load(filename(directory,fold,index))
    check(result['engine']==code() and result['petition']==block and
          result['fold']==fold and result['index']==index,'wrong prices')
    return result,digest


def read(directory,petitions,fold,source,limit):
    labels=[]
    digests=[]
    for i,(block,_,h) in enumerate(pet.read(petitions,fold,source,limit)):
        r,d=record(directory,fold,i*BLOCK,h)
        values=exact(r['prices'],block['rows'])
        check(len(values)==BLOCK and all(v[0][1]>=0 for v in values),'starting timing')
        labels.extend(values)
        digests.append(d)
    if limit is None or limit==N[fold]:
        summary=json.loads((directory/(fold+'.json')).read_bytes())
        check(summary['blocks']==digests and summary['engine']==code() and summary['fold']==fold,
              'price manifest')
    return labels,sha(raw(digests))


def run(a):
    freeze()
    check(2<=a.batch<=192,'batch size')
    t=cpu()
    start=time.monotonic()
    data,h=plan(a.input,a.fold)
    original,known=tree.costs(a.input,a.fold,h,'decoded')
    traces=pet.read(a.petition,a.fold,h,a.limit or None)
    a.out.mkdir(parents=True,exist_ok=True)
    counter=Counter()
    cpu_map=0.
    hashes=[]
    for j,(petition,_,block) in enumerate(traces):
        i=j*BLOCK
        path=filename(a.out,a.fold,i)
        rows=petition['rows']
        if path.exists() and not a.regenerate:
            obj,d=record(a.out,a.fold,i,block)
            values=exact(obj['prices'],rows)
            check(all(q[0]==original[i+k][0] for k,q in enumerate(values)),'different baseline')
            hashes.append(d)
            counter.update(obj['counters'])
            continue
        stats=Counter()
        graphs={}
        for k,r in enumerate(rows):
            rebuilt=pet.recheck(data[i+k],r,stats,full=a.audit)
            graphs.update(rebuilt)
        before=cpu()
        prices,bad=measure(graphs,a.batch)
        if a.repeat and not j:
            ids=sorted(graphs)[:32]
            second,again=measure({k:graphs[k] for k in ids},17)
            check(not again and all(second[v]==prices[v] for v in ids),'changed rebatched costs')
            print('rebatch',len(ids),sha(raw(second)),flush=True)
        used=cpu()-before
        cpu_map+=used
        values=exact(prices,rows)
        for k,q in enumerate(values):
            check(q[0]==original[i+k][0] and q[0][1]>=0,'starting price or timing changed')
        stats.update(parents=len(values),graphs=len(graphs),rejected=len(bad),
                     late=sum(-100.<slack<0 for _,slack,_ in prices.values()))
        body=dict(engine=code(),petition=block,fold=a.fold,index=i,prices=prices,
                  rejected=bad,counters=dict(stats))
        hashes.append(dump(path,body))
        counter.update(stats)
        print('map',a.fold,i+BLOCK,*(counter[z] for z in ('graphs','rejected','late')),
              round(used,4),round(cpu_map,4),round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)
    result=raw(dict(engine=code(),fold=a.fold,blocks=hashes,baseline=known,counters=counter))+b'\n'
    if counter['parents']==N[a.fold]:
        out=a.out/(a.fold+'.json')
        if out.exists():check(out.read_bytes()==result,'implementation drift')
        else:out.write_bytes(result)
    print('sealed',a.fold,sha(result),dict(counter),round(cpu_map,4),round(cpu()-t,4),
          round(time.monotonic()-start,3),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('input','petition','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--fold',choices=('fit','dev'),required=True)
    ap.add_argument('--batch',type=int,default=96)
    ap.add_argument('--limit',type=int,default=0)
    for k in ('audit','regenerate','repeat'):ap.add_argument('--'+k,action='store_true')
    run(ap.parse_args())
