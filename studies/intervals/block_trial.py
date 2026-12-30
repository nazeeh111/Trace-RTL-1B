"""Joint architecture and prefix contest with sealed, disjoint tickets.

An arm may choose the carry encoding, one of two cell constructions and
one program over all carry blocks. No method can inspect a mapped graph
until every choice is frozen. Three mechanistic arms each vary both
consumer sets of a Sklansky graph. The original graph is supplied by a
separate control. The best across mechanistic arms is never a submission.
"""
from block_optimizer import (
    Prefix, atlas, choose_switch, classical, enumerate_all, estimate, fixed_switch,
    heuristic, load, load_actor, np, proposal, require, rollout, sha, structural_switch,
    score, template_ids, template_mask, tickets, torch, code as search,
)
from block_price import combine, observe
from collect_blocks import (
    Path, anchor_record, argparse, choices, cpu, gc, identity, json, library, outcome,
    raw, random, read, resource, restore, stamp, time, validate, zlib, Counter,
    code as collection,
)
from carry_trial import (
    lab, mapped_rtl, open_db, sealed, code as instruments,
)
from fit_blocks import code as training
from portfolio import describe, load as load_set, selection
from fit_portfolio import code as set_training
from portfolio_mean import code as prior_code, select as select_mean
import sqlite3


def code():
    sources = search()+collection()+training()+instruments()+set_training()+prior_code()
    return sha(Path(__file__).read_bytes()+sources.encode())


def models(folder, book):
    paths = {k:folder/('block-'+k)/'int8.safetensors'
             for k in ('joint','separate','shuffle','trace')}
    prices = {}
    fingerprint = {}
    panels = []
    for name,path in paths.items():
        learned,meta = load(path)
        cfg = meta['training']['config']
        panel = cfg['panel']
        require(meta['precision']=='int8' and cfg['loss']==name and cfg['engine']==training()
                and panel['config']['fold']=='train' and panel['parents']==256
                and panel['config']['data']==book, 'incompatible training run')
        prices[name] = learned
        fingerprint[name] = sha(path.read_bytes())
        panels.append(panel['seal'])
    require(len(set(panels))==1, 'unmatched donors')
    actor_path = folder/'actor/int8.safetensors'
    writer,meta = load_actor(actor_path)
    cfg = meta['training']['config']
    require(meta['precision']=='int8' and cfg['panel']['parents']==256 and
            cfg['panel']['cfg']['dataset']==book and cfg['panel']['cfg']['part']=='train',
            'foreign policy')
    fingerprint['actor'] = sha(actor_path.read_bytes())
    prices['analytic'] = None
    sets = {}
    panel_ids = []
    for mode in ('set','individual','unary','shuffle'):
        path = folder/('portfolio-'+mode)/'int8.safetensors'
        model,info = load_set(path)
        cfg = info['training']['config']
        p = cfg['panel']
        require(info['precision']=='int8' and cfg['mode']==mode and cfg['engine']==set_training()
                and p['parents']==256 and p['config']['fold']=='train'
                and p['config']['data']==book, 'different set training panel')
        panel_ids.append(p['seal'])
        sets[mode] = model
        fingerprint['portfolio_'+mode] = sha(path.read_bytes())
    require(len(set(panel_ids))==1, 'set labels differ')
    path = folder/'portfolio-means.json'
    mean = json.loads(path.read_bytes())
    require(mean['engine']==prior_code() and mean['config']==p['config'] and
            mean['tables']['all']['parents']==204, 'different empirical order population')
    sets['mean'] = mean['tables']
    fingerprint['portfolio_mean'] = sha(path.read_bytes())
    return prices,writer,sets,fingerprint


def material(row, lib):
    values = restore(row)
    options = list(choices(values,row['width'],lib))
    tags = [address for address,_ in options]
    cells = [item for _,item in options]
    ids = [tags.index((k,0)) for k in range(3)]
    assigned = random.Random('carry.cell.1/'+row['digest']).randrange(3)
    return values,cells,ids,assigned


def panel(n,cells,features,values,admitted):
    """Match the same 18-program shortlist across all set controls.

    Training uses a randomized shifted program as the third topology
    per cell, deployment uses a rounded writer proposal in that slot.
    """
    _,trees = atlas(n)
    ids = template_ids(n)
    selected = []
    fallback = 0
    panel_mask = np.zeros_like(admitted)
    for i,b in enumerate(cells):
        allowed = admitted[i].copy()
        fixed = [ids['linear'],ids['sk']]
        allowed[fixed] = False
        if allowed.any():
            j = int(np.where(allowed,score(values[i]),np.inf).argmin())
        else:
            j = ids['bk']
            fallback += 1
        panel_mask[i,[*fixed,j]] = True
        selected.extend((i,k) for k in (*fixed,j))
    items = [(i,trees[j],cells[i].graph(n+1,trees[j]).score()) for i,j in selected]
    x,r = describe(features,[b.encoding for b in cells],items)
    receipt = sha(raw([(i,p.jump,sz) for i,p,sz in items]))
    return selected,panel_mask,x[None],r[None],dict(size=len(items),pool=receipt,fallback=fallback)


def plan(row,lib,networks,writer,sets,supplied=None):
    start = cpu()
    w,n = row['width'], row['width']-1
    _,cells,base_ids,assigned = material(row,lib) if supplied is None else supplied
    anchor = base_ids[assigned]
    labels = [b.encoding for b in cells]
    features = [observe(anchor_record(b,w)) for b in cells]
    data = combine(features)
    shared = cpu()-start
    offers = {}
    costs = {}
    notes = {}
    all_metrics = {}
    charges = {}
    for name,net in networks.items():
        tick = cpu()
        with torch.no_grad():
            terms = net(data) if net is not None else estimate(data)
            values = enumerate_all(terms,name=='separate')
        all_metrics[name] = terms,values
        charges[name] = cpu()-tick

    def add(tag, records, stats, tick, prior=0.):
        picked = {}
        for item in records:
            b = cells[item['cell']]
            tree = Prefix(tuple(item['jump']))
            g = b.graph(w,tree)
            h = sha(g.binary())
            picked.setdefault(h,dict(item,encoding=b.encoding,graph=h,score=g.score()))
        require(0<len(picked)<=3,'three tickets')
        offers[tag] = list(picked.values())
        notes[tag] = stats
        costs[tag] = cpu()-tick+prior

    # Existing conventional schedules are present in the legal atlas.
    t = cpu()
    add('standard',[proposal(anchor,classical(n,k)) for k in ('bk','sk','linear')],{},t)
    anchor_graph = offers['standard'][-1]['graph']
    for name,kind in [('sk_roots','sk'),('linear_roots','linear')]:
        t = cpu()
        add(name,[proposal(j,classical(n,kind)) for j in base_ids],{},t)
        require(len(offers[name])==3,'duplicate roots')
    # The structural control uses the same programs as exhaustive learned
    # search. Its templates-only ablation receives the exact AIG sizes.
    t = cpu()
    grid,eligible,counts = heuristic(w,cells)
    cost = cpu()-t
    catalogue = template_mask(n,len(cells))
    for name,mask in [('structural',eligible),('templates',catalogue)]:
        t = cpu()
        add(name,tickets(n,grid,mask,labels),counts,t,cost)
    # Exact surrogate scans also expose the value of a restricted grammar
    # and the value of changing cells at all.
    full = np.ones_like(catalogue)
    fixed = np.zeros_like(catalogue)
    fixed[anchor] = True
    for name,source,mask in (
        ('grid','joint',full),('catalogue','joint',catalogue),
        ('fixed','joint',fixed),('prior_grid','analytic',full)):
        t = cpu()
        y = all_metrics[source][1].numpy()
        add(name,tickets(n,y,mask,labels),dict(programs=int(mask.sum())),t,charges[source])
    for name,source,proposal_model in (
        ('actor','joint',writer),('mirror','joint','mirror'),('neutral','joint','neutral'),
        ('analytic','analytic','mirror'),('shuffled','shuffle',writer),
        ('separate','separate',writer),('trace','trace',writer)):
        t = cpu()
        price,y = all_metrics[source]
        mask,detail = rollout(price,y,proposal_model,source=='separate')
        if name=='actor':
            admitted = mask
            actor_cpu = cpu()-t+charges[source]
        add(name,tickets(n,y.numpy(),mask,labels),detail,t,charges[source])

    t = cpu()
    values = all_metrics['joint'][1].numpy()
    ids,panel_mask,x,r,receipt = panel(n,cells,features,values,admitted)
    cost = cpu()-t+actor_cpu
    trees = atlas(n)[1]
    for key,model in sets.items():
        if key=='mean':
            for name,level in (('global',None),('width',w)):
                t = cpu()
                pick = select_mean(model,labels,level)
                chosen = [proposal(i,trees[j]) for i,j in (ids[k] for k in pick)]
                add('portfolio_'+name,chosen,receipt,t,cost)
            continue
        t = cpu()
        with torch.no_grad():
            pick = selection(*model(x,r))[0].tolist()
        chosen = [proposal(i,trees[j]) for i,j in (ids[k] for k in pick)]
        add('portfolio_'+key,chosen,receipt,t,cost)
    t = cpu()
    add('portfolio_price',tickets(n,values,panel_mask,labels),receipt,t,cost)

    # Every encoding gets its own four-vertex intervention. These arms
    # quantify a mechanism and are not a candidate pool for the actor.
    terms,_ = all_metrics['joint']
    for enc,j in enumerate(base_ids):
        t = cpu()
        chosen,note = choose_switch(terms,j)
        add('bridge'+str(enc),chosen,note,t,charges['joint'])
    t = cpu()
    chosen,note = fixed_switch(n,anchor)
    add('canonical',chosen,note,t)
    t = cpu()
    chosen,note = structural_switch(n,anchor,cells[anchor])
    add('mechanical',chosen,note,t)
    for tag in ('bridge0','bridge1','bridge2','canonical','mechanical'):
        require(len(offers[tag])==3,'incomplete treatment')
    return dict(parent=row['digest'],width=w,encoding=assigned,anchor=anchor_graph,
                cells=[identity(b) for b in cells],offers=offers,seal=sha(raw(offers)),
                programs=len(cells)*len(atlas(n)[1]),shared=shared,prices=charges,
                costs=costs,diagnostics=notes,cpu=cpu()-start)


def reconstruct(row,lib,record,supplied=None):
    values,cells,ids,assigned = material(row,lib) if supplied is None else supplied
    w = row['width']
    require(record['parent']==row['digest'] and record['encoding']==assigned
            and [identity(b) for b in cells]==record['cells']
            and record['seal']==sha(raw(record['offers'])), 'changed cell or receipt')
    pool = {}
    for choices_ in record['offers'].values():
        require(0<len(choices_)<=3,'budget')
        for e in choices_:
            b = cells[e['cell']]
            tree = Prefix(tuple(e['jump']))
            g = b.graph(w,tree)
            h = sha(g.binary())
            require(tree.n==w-1 and h==e['graph'] and b.encoding==e['encoding']
                    and raw(g.score())==raw(e['score']), 'incorrect replay')
            pool[h] = g
    line = cells[ids[assigned]].graph(w,classical(w-1,'linear'))
    require(sha(line.binary())==record['anchor'] and record['anchor'] in pool,
            'mistaken reference')
    return values,pool


def cached(src, idx, row, plan):
    if src is None:
        return {},{}
    old = src.execute('select item from attempts where idx=? and parent=? and fold=?',
                      (idx,row['digest'],'train')).fetchone()
    if not old:
        return {},{}
    v = json.loads(zlib.decompress(old[0]))
    require(v['plan']['anchor']==plan['anchor'] and v['plan']['seal']==sha(raw(v['plan']['offers'])),
            'nonidentical cache')
    return v['metrics'],v['rtl']


def verify(row,lib,record,rtl,cache):
    t = cpu()
    values,pool = reconstruct(row,lib,record)
    high = validate(values,row['width'],pool)
    proof = cpu()-t
    tick = cpu()
    direct,emitted = cache
    # Cache lookups are by full AIG digest and happen after the seal.
    old = {h:v for h,v in direct.items() if h in pool and 'area' in v}
    metrics = outcome({h:pool[h] for h in sorted(pool)},old)
    map_cpu = cpu()-tick
    tick = cpu()
    labels = {}
    reuse = 0
    if rtl:
        spec = lab.verilog(pool[record['anchor']])
        for h in sorted(pool):
            existing = emitted.get(h,{})
            if existing.get('cec'):
                require(existing['candidate']==sha(lab.verilog(pool[h])) and
                        existing['spec']==sha(spec), 'unmatched RTL')
                labels[h] = existing
                reuse += 1
            else:
                labels[h] = mapped_rtl(spec,pool[h])
    return dict(plan=record,symbolic=high,metrics=metrics,rtl=labels,
                reused=len(old),reused_rtl=reuse,proof=proof,map_cpu=map_cpu,
                rtl_cpu=cpu()-tick,verify_cpu=cpu()-t)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    beginning = cpu()
    wall = time.monotonic()
    book = read(a.book)
    bank = sha(raw(book))
    lib = library()
    networks,writer,sets,ids = models(a.folder,bank)
    source = None
    if a.cache:
        source = sqlite3.connect(a.cache.resolve().as_uri()+'?mode=ro',uri=True)
        meta = json.loads(source.execute('select config from header').fetchone()[0])
        require(meta['engine']==instruments() and meta['book']==bank and
                meta['technology']==stamp() and meta['fold']=='train', 'foreign cache')
    cfg = dict(engine=code(),book=bank,technology=stamp(),weights=ids,fold='train',
               start=a.start,end=a.end,rtl_every=a.rtl_every,cap=3,proposal_seconds=180)
    db = open_db(a.out,cfg)
    initial = cpu()-beginning
    stats = Counter()
    print('setup',sha(raw(cfg)),round(initial,4),flush=True)
    for i in range(a.start+a.lane,a.end,a.stride):
        row = book['parts']['train'][i]
        key = row['digest'],'train',i
        if db.execute('select 1 from attempts where parent=?',(key[0],)).fetchone():
            continue
        rec = sealed(db,i,lambda:plan(row,lib,networks,writer,sets))
        require(rec['cpu']+initial<180.,'cold-start budget')
        use_rtl = a.rtl_every>0 and (i-a.start)%a.rtl_every==0
        item = verify(row,lib,rec,use_rtl,cached(source,i,row,rec))
        item.update(index=i,setup=initial,peak=resource.getrusage(0).ru_maxrss)
        with db:
            db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(item),5)))
        stats.update(n=1,mapped=len(item['metrics']),rtl=len(item['rtl']),
                     reused=item['reused'],errors=sum('area' not in m
                     for k in ('metrics','rtl') for m in item[k].values()))
        print(i,dict(stats),*(round(x,3) for x in [rec['cpu'], item['proof'],
              item['map_cpu'],item['rtl_cpu'],cpu()-beginning,time.monotonic()-wall]),
              item['peak'],flush=True)
        gc.collect()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('book','folder','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--cache',type=Path)
    for k,v in dict(start=3584,end=3712,rtl_every=16,lane=0,stride=1).items():
        p.add_argument('--'+k,type=int,default=v)
    a = p.parse_args()
    require(3456<=a.start<a.end<=3800 and 0<=a.lane<a.stride and a.rtl_every>=0,'training window')
    run(a)
