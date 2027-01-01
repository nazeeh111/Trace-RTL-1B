"""Construct an unpriced petition for every complete gate/word transaction.

Save plans, technology features and external truth checks before pricing.
Fit sampling is deterministic and outcome-independent. The development
petition covers every de-duplicated proposal in this finite family.
Reconstruction uses the saved edits and regenerates eligibility separately.
"""
import closed_tree as tree
import closed_quotient as flow
import closed_rebind as edit
from closed_tree import (plan,Path,check,raw,sha,Counter,freeze,json,cpu,resource,
                         N,dump,load,enc,argparse,solution)
from closed_rebind import (problem,reference,bind,words_for,controls,edits)
from closed_quotient import np
import itertools

BLOCK=8
LIMIT=24


def code():
    return sha(Path(__file__).read_bytes()+(tree.code()+edit.code()+flow.code()).encode())


def rootcheck(row,candidates):
    c=candidates[0]
    first=row['cells'][0]
    check(c['full']==first['full'] and c['graph']==first['graph'] and c['stale']==0 and
          c['type']=='root' and c['term'][0]==-1,'root not first')


def groups(z,old,words):
    if z.gate<0:return 'root' if words==old else 'silent'
    if z.stale:return 'repair'
    return 'fixed' if words==old else 'both'


def new(row,stats):
    """Merge identical complete graphs and preserve mechanism membership.

    A graph reachable without recoding cannot count as requiring a repair,
    even when a second derivation happens to use one.
    """
    p,w=problem(row)
    ref=reference(p)
    old=controls(p)
    unique={}
    priority=dict(root=0,fixed=1,silent=2,both=3,repair=4)
    for e in edits(p,w,stats,True):
        for method,words in words_for(len(p.inputs)-2,e.rows,old):
            r=e.repair(p,words)
            kind=groups(e,old,words)
            stats['proposals']+=1
            stats[kind+'_derivations']+=1
            g,tag,n=enc.close_graph(r,e.program,ref)
            stats['assignments']+=n
            key=sha(g.binary()) if g is not None else None
            t=dict(term=e.token(),stale=e.stale,variants=e.variants(),words=words,
                   method=method,gate=(e.program.gates,e.program.roots),
                   type=kind,graph=key,full=tag)
            if tag in unique:
                previous=unique[tag][0]
                check(key==previous['graph'],'same full graph with dissimilar surrogate')
                if priority[previous['type']]<=priority[kind]:continue
            unique[tag]=(t,g)
    return list(unique.values())


def sampler(entries,stats,fold):
    """At most 24 fit edits. Development uses the complete finite petition."""
    def tag(k):return entries[k][0]['full']
    if fold=='dev' or len(entries)<=LIMIT+1:return list(range(len(entries)))
    universe=list(range(1,len(entries)))
    small={}
    for k in universe:
        z,g=entries[k]
        w=solution(z['gate'])
        if g is None:small[k]=(0,0,0,w.charge(),z['stale'])
        else:
            n,parts,weights,roots=flow.quotient(g)
            bill=flow.cover(n,parts,weights,roots,False)[0]
            small[k]=(bill,*g.score(),w.charge(),z['stale'])
    rankings=[]
    for j in range(5):
        order=sorted(universe,key=lambda k:(small[k][j],tag(k)))
        rankings.append(order)
    for group in ('repair','fixed','silent','both'):
        order=[k for k in rankings[0] if entries[k][0]['type']==group]
        rankings.append(order)
    rankings.append(sorted(universe,key=tag))
    # Round-robin over feature preferences and stratified signed-area
    # rankings. Sorting selected indices restores the grammar order.
    kept={0}
    for choices in itertools.zip_longest(*rankings):
        for k in choices:
            if k is not None:kept.add(k)
            if len(kept)==LIMIT+1:return sorted(kept)
    raise ValueError('fit quota not filled')


def feature(g):
    if g is None:
        return (np.zeros((1,flow.D),np.float16),np.zeros((1,1),np.int8),np.zeros(5,np.int32))
    return flow.describe(g,True)


def build(rows,fold):
    count=Counter()
    trace=[]
    cache={}
    vectors=[]
    offsets=[]
    for j,row in enumerate(rows):
        population=new(row,count)
        allcells=[v[0] for v in population]
        rootcheck(row,allcells)
        tags=[v['full'] for v in allcells]
        check(len(set(tags))==len(allcells),'unmerged graph')
        count['population']+=len(population)
        take=sampler(population,count,fold)
        if fold=='dev':check(take==list(range(len(population))),'dev subsampling')
        count['retained']+=len(take)
        cells=[]
        for k in take:
            c,g=population[k]
            key=c['graph']
            if key not in cache:
                cache[key]=len(vectors)
                vectors.append(feature(g))
            offsets.append((j,len(cells),cache[key]))
            cells.append(c)
            count[c['type']+'_kept']+=1
        trace.append(dict(key=row['key'],origin=row['origin'],x=row['x'],y=row['y'],
                          all=sha(raw(allcells)),population=len(population),cells=cells))
    count['surrogates']+=len(vectors)
    boundaries=np.cumsum([0,*[len(x) for x,_,_ in vectors]],dtype=np.int32)
    arrays=dict(offsets=boundaries,features=np.concatenate([x for x,_,_ in vectors]),
                edges=np.concatenate([z.flatten() for _,z,_ in vectors]),
                bills=np.stack([b for _,_,b in vectors]),address=np.asarray(offsets,np.int32))
    return trace,arrays,count


def recheck(root,t,counters,full=False):
    """Independent witness readback, rebuilding each gate and assignment."""
    p,w=problem(root)
    n=len(p.inputs)
    old=controls(p)
    check(raw([root['key'],root['origin'],root['x'],root['y']])==
          raw([t['key'],t['origin'],t['x'],t['y']]),'wrong problem')
    req=reference(p)
    rootcheck(root,t['cells'])
    lookup={e.token():e for e in edits(p,w,strict=True)}
    graphs={}
    seen=set()
    for c in t['cells']:
        k,v=c['term']
        e=lookup[k,tuple(v)]
        z=solution(c['gate'])
        check(z==e.program and c['variants']==e.variants() and c['stale']==e.stale,
              'bad reconstruction')
        words=tuple(c['words'])
        check((c['method'],words) in words_for(n-2,e.rows,old) and
              c['type']==groups(e,old,words),'different selection')
        r=e.repair(p,words,strict=full)
        g,tag,size=enc.close_graph(r,z,req)
        check(tag==c['full'] and tag not in seen,'changed external netlist')
        seen.add(tag)
        key=sha(g.binary()) if g is not None else None
        check(key==c['graph'],'changed graph')
        counters.update(programs=1,assignments=size)
        if key is not None:graphs[key]=g
        else:counters.update(trivial=1)
    return graphs


def part(directory,fold,index):
    stem=directory/f'{fold}-{index:04d}'
    return stem.with_suffix('.json.gz'),stem.with_suffix('.npz')


def validate_block(directory,fold,index,expected,source):
    path,bundle=part(directory,fold,index)
    manifest,h=load(path)
    check(h==expected and manifest['input']==source and manifest['engine']==code() and
          manifest['fold']==fold and manifest['index']==index and len(manifest['rows'])==BLOCK,
          'petition binding')
    arrays,info=flow.read_chunk(bundle)
    check(manifest['checksum']==info['content'] and info['source']==source
          and info['index']==index and info['petition']==code() and info['fold']==fold,
          'partition manifest')
    return manifest,arrays,h


def read(directory,fold,source,limit=None):
    n=N[fold] if limit is None else limit
    check(0<n<=N[fold] and n%BLOCK==0,'partition bound')
    if n==N[fold]:
        stamp=(directory/(fold+'.json')).read_bytes()
        summary=json.loads(stamp)
        check(summary['engine']==code() and summary['fold']==fold
              and summary['input']==source and len(summary['blocks'])==n//BLOCK,'wrong summary')
    for i in range(0,n,BLOCK):
        if n==N[fold]:expected=summary['blocks'][i//BLOCK]
        else:expected=load(part(directory,fold,i)[0])[1]
        yield validate_block(directory,fold,i,expected,source)


def run(a):
    freeze()
    t=cpu()
    roots,h=plan(a.input,a.fold)
    count=Counter()
    a.out.mkdir(parents=True,exist_ok=True)
    blocks=[]
    total=N[a.fold]
    n=total if not a.limit else a.limit
    check(n<=total and n%BLOCK==0 and n>0,'block size')
    for i in range(0,n,BLOCK):
        path,bundle=part(a.out,a.fold,i)
        if path.exists():
            item,d=load(path)
            validate_block(a.out,a.fold,i,d,h)
            if not a.regenerate:
                blocks.append(d)
                count.update(item['counters'])
                continue
        rows,arr,stats=build(roots[i:i+BLOCK],a.fold)
        stats=dict(stats)
        count.update(stats)
        meta=dict(source=h,index=i,petition=code(),code=flow.code(),fold=a.fold,
                  content=flow.checksum(arr))
        tmp=bundle.with_suffix('.writing')
        if bundle.exists():
            _,saved=flow.read_chunk(bundle)
            check(saved==meta,'mismatched features')
        else:
            with tmp.open('wb') as f:
                np.savez_compressed(f,**arr,header=np.frombuffer(raw(meta),np.uint8))
            tmp.replace(bundle)
        record=dict(engine=code(),input=h,index=i,fold=a.fold,checksum=meta['content'],
                    counters=stats,rows=rows)
        blocks.append(dump(path,record))
        print('petition',a.fold,i+BLOCK,*(count[k] for k in
              ('terms','distinct','rescued','population','retained','surrogates')),
              round(cpu()-t,3),resource.getrusage(0).ru_maxrss,flush=True)
    stamp=raw(dict(engine=code(),input=h,fold=a.fold,blocks=blocks,counters=dict(count)))+b'\n'
    if n==total:
        name=a.out/(a.fold+'.json')
        if name.exists():check(stamp==name.read_bytes(),'manifest changed')
        else:name.write_bytes(stamp)
    print('sealed',a.fold,n,h,sha(stamp),dict(count),round(cpu()-t,3),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--fold',choices=('fit','dev'),required=True)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--regenerate',action='store_true')
    run(ap.parse_args())
