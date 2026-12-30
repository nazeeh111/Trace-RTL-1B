"""Sealed two-decision trial on never used synthetic TRAIN parents.

Write the first decisions before constructing terminal AIGs. The active
experiment spends one implementation on the final proposal and two on
the corresponding partial counterfactuals. Separate one-ticket runs
enable the hold actions. No results are pooled across methods.
"""
from journeys import (
    Path, Prefix, classical, describe, features_for, identity, material,
    np, paths, raw, require, sha, torch, code as grammar,
)
from collect_journeys import (
    Counter, argparse, cpu, gc, json, library, outcome, read, resource,
    stamp, time, validate, zlib,
)
from fit_bellman import MODES, load, code as training
from collect_blocks import anchor_record
from block_math import design, direct, time_metric
from block_optimizer import score
from block_price import combine, observe, load as load_price
from fit_blocks import code as pricing
from carry_trial import (
    conventional, lab, mapped_rtl, normalize, open_db, rebuild, sealed,
    code as instruments,
)
from switch_barrier import certificate

PLAYERS = ('delayed','myopic','shuffle','cold','fixed_delayed','fixed_myopic')
CONTROLS = ('direct','means','structural','price')
TRIALS = (*PLAYERS,*CONTROLS)


def code():
    inputs = grammar()+training()+pricing()+instruments()
    return sha(Path(__file__).read_bytes()+inputs.encode())


def models(folder,bank):
    nets = {}
    ids = {}
    panels = []
    for name in (*MODES,'cold'):
        tag = 'delayed' if name=='cold' else name
        file = 'initial' if name=='cold' else 'int8'
        path = folder/('bellman-'+tag)/(file+'.safetensors')
        net,m = load(path)
        cfg = m['training']['config']
        panel = cfg['panel']
        require(m['precision']=='int8' and cfg['mode']==tag and cfg['engine']==training()
                and panel['config']['fold']=='train' and panel['config']['data']==bank
                and panel['parents']==256, 'wrong training population')
        require((m['training']['epoch']==-1)==(name=='cold'), 'wrong initial state')
        if tag in ('delayed','shuffle'):
            require(cfg['second']==ids['second'],'different companion')
        else:
            require(cfg['second'] is None,'unexpected continuation input')
        nets[name] = net
        ids[name] = sha(path.read_bytes())
        panels.append(panel['seal'])
    path = folder/'bellman-means.json'
    prior = json.loads(path.read_bytes())
    require(prior['config']==dict(engine=training(),panel=panel) and len(set(panels))==1,
            'different empirical policy population')
    ids['means'] = sha(path.read_bytes())
    path = folder/'block-joint/int8.safetensors'
    net,info = load_price(path)
    cfg = info['training']['config']
    panel = cfg['panel']
    require(info['precision']=='int8' and cfg['engine']==pricing() and cfg['loss']=='joint'
            and panel['config']['fold']=='train' and panel['config']['data']==bank
            and panel['parents']==256, 'foreign price control')
    ids['price'] = sha(path.read_bytes())
    return nets,prior['tables'],net,ids


def commit(db,index,v):
    """Persist exactly the observable set and first decisions."""
    payload = raw(v)
    before = db.execute('select item from firsts where idx=?',(index,)).fetchone()
    if before is not None:
        require(before[0]==payload, 'changed first decision')
    else:
        with db:
            db.execute('insert into firsts values(?,?)',(index,payload))
    return sha(payload)


def choose_first(view,nets):
    require(not view['final'] and all(not a['ends'] for a in view['branches']),
            'terminal graph visible before commitment')
    x = features_for(view)[0]
    decisions = {}
    for tag in PLAYERS:
        fixed = tag.startswith('fixed_')
        net = nets[tag.removeprefix('fixed_')]
        ids = [i for i,a in enumerate(view['branches'])
               if not fixed or a['encoding']==view['default']]
        choices = torch.tensor([0,*[i+1 for i in ids]])
        score1 = net(x[choices][None])[0]
        active = ids[int(score1[1:].argmax())]
        decisions[tag] = dict(first=active,hold=int(score1.argmax())==0)
    data = dict(observations=sha(raw(view)),decisions=decisions)
    return data,x


def follow(view,firsts,nets,tables,price,bodies):
    """Only now use the terminal graphs. No measured costs are available."""
    w = view['width']
    n = w-1
    branches = view['branches']
    first,y,z = features_for(view)
    second = nets['second'](y[None])[0]
    active = {}
    natural = {}
    root = view['roots'][view['default']]
    for tag,d in firsts['decisions'].items():
        branch = d['first']
        j = int(second[branch,1:].argmax())
        active[tag] = branch,j
        b = branches[branch]
        natural[tag] = root if d['hold'] else [b['first'],*b['ends']][int(second[branch].argmax())]

    terminals = view['final']
    def origin(h):
        # A terminal can be reached from either of two first edits.
        # For a direct control use the first such route in fixed order.
        return next((i,a['ends'].index(h)) for i,a in enumerate(branches) if h in a['ends'])
    control = nets['direct'](z[None])[0]
    active['direct'] = origin(terminals[int(control[1:].argmax())])
    natural['direct'] = [root,*terminals][int(control.argmax())]
    means = tables[str(w)]
    active['means'] = means['first'],means['second']
    items = [view['catalog'][h] for h in terminals]
    proxy = np.array([(.62*a,.2+.025*b) for a,b in (t['score'] for t in items)])
    active['structural'] = origin(terminals[int(score(proxy).argmin())])
    q = price(combine([observe(anchor_record(b,w)) for b in bodies]))
    ids = torch.tensor([t['encoding'] for t in items])
    programs = [Prefix(tuple(t['jump'])) for t in items]
    values = time_metric(*direct(q.cut(ids),*design(n,programs)),q.beta).numpy()
    active['price'] = origin(terminals[int(score(values).argmin())])
    require(set(active)==set(TRIALS),'missing treatment')
    return active,natural,first


def signature(g):
    return dict(graph=sha(g.binary()),score=g.score())


@torch.no_grad()
def plan(row,lib,players,tables,price,db,index,supplied=None):
    start = cpu()
    w,n = row['width'],row['width']-1
    _,bodies,default = material(row,lib) if supplied is None else supplied
    glimpse,_ = describe(w,bodies,default,initial=True)
    intent,x = choose_first(glimpse,players)
    pledge = commit(db,index,intent)
    view,_ = describe(w,bodies,default)
    active,natural,again = follow(view,intent,players,tables,price,bodies)
    require(torch.equal(x,again),'early information changed')
    shared = cpu()-start
    offers = {}
    costs = {}
    notes = {}

    def key(enc,tree,standard=False):
        metadata = dict(tree=normalize(tree)) if standard else dict(jump=tree.jump)
        return dict(encoding=enc,**metadata,**signature(bodies[enc].graph(w,tree)))

    def add(name,entries,note,t):
        items = {}
        for item in entries:
            items.setdefault(item['graph'],item)
        require(1<=len(items)<=3,'ticket cap')
        offers[name] = list(items.values())
        costs[name] = cpu()-t
        notes[name] = note

    for tag in ('standard','dynamic'):
        t = cpu()
        choices,details = conventional(bodies[default],w,tag)
        add(tag,[key(default,tree,True) for tree in choices],details,t)
    order = [default,*[i for i in range(3) if i!=default]]
    for tag,kind in [('roots','sk'),('lines','linear')]:
        t = cpu()
        add(tag,[key(i,classical(n,kind)) for i in order],{},t)
        require(len(offers[tag])==3,'duplicate cell')
    anchor = offers['lines'][0]['graph']
    require(anchor==offers['standard'][-1]['graph'] and
            [item['graph'] for item in offers['roots']]==[view['roots'][i] for i in order],
            'unmatched control')

    for tag,(first,second) in active.items():
        t = cpu()
        rec = view['branches'][first]
        b = rec['encoding']
        path = paths(n)[rec['branch']]
        option = path.continuations[second]
        entries = [key(b,t) for t in (option.final,path.first,option.other)]
        require(entries[0]['graph']==rec['ends'][second] and entries[1]['graph']==rec['first'],
                'different journey')
        proof = certificate(n,option.offsets)
        note = dict(first=first,second=second,branch=rec['branch'],encoding=b,
                    shift=option.offsets,bound={k:v for k,v in proof.items() if k!='blocks'})
        add(tag,entries,note,t)
        require(len(offers[tag])==3,'missing counterfactual')
    for tag,h in natural.items():
        t = cpu()
        rec = view['catalog'][h]
        proposal = key(rec['encoding'],Prefix(tuple(rec['jump'])))
        require(proposal['graph']==h and (h==view['roots'][default] or
                h in [item['graph'] for item in offers[tag][:2]]), 'unrelated held graph')
        add('play_'+tag,[proposal],{},t)
    return dict(parent=row['digest'],width=w,encoding=default,anchor=anchor,
                bodies=list(map(identity,bodies)),offers=offers,seal=sha(raw(offers)),
                firsts=intent,pledge=pledge,diagnostics=notes,shared=shared,
                costs=costs,cpu=cpu()-start)


def reconstruct(row,lib,record,supplied=None):
    values,bodies,default = material(row,lib) if supplied is None else supplied
    w = row['width']
    require(record['parent']==row['digest'] and record['encoding']==default and
            record['bodies']==list(map(identity,bodies)) and
            record['seal']==sha(raw(record['offers'])) and
            record['pledge']==sha(raw(record['firsts'])), 'unmatched receipt')
    pool = {}
    for choices in record['offers'].values():
        require(1<=len(choices)<=3,'ticket count')
        for item in choices:
            b = bodies[item['encoding']]
            tree = rebuild(w,item['tree']) if 'tree' in item else Prefix(tuple(item['jump']))
            g = b.graph(w,tree)
            h = sha(g.binary())
            require(h==item['graph'] and raw(g.score())==raw(item['score']), 'different graph')
            pool[h] = g
    line = bodies[default].graph(w,classical(w-1,'linear'))
    require(sha(line.binary())==record['anchor'] and record['anchor'] in pool, 'anchor')
    return values,pool


def verify(row,lib,plan,rtl):
    start = cpu()
    values,pool = reconstruct(row,lib,plan)
    high = validate(values,row['width'],pool)
    proof = cpu()-start
    t = cpu()
    mapped = outcome({h:pool[h] for h in sorted(pool)})
    spent = cpu()-t
    t = cpu()
    source = lab.verilog(pool[plan['anchor']])
    emitted = {h:mapped_rtl(source,pool[h]) for h in sorted(pool)} if rtl else {}
    return dict(plan=plan,symbolic=high,metrics=mapped,rtl=emitted,proof=proof,
                map_cpu=spent,rtl_cpu=cpu()-t,verify_cpu=cpu()-start)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = cpu()
    wall = time.monotonic()
    book = read(a.book)
    bank = sha(raw(book))
    lib = library()
    players,tables,price,ids = models(a.folder,bank)
    cfg = dict(engine=code(),book=bank,technology=stamp(),weights=ids,fold='train',
               protocol=sha(Path(__file__).with_name('TRIAL_PLAN.md').read_bytes()),
               start=a.start,end=a.end,rtl_every=a.rtl_every,cap=3,proposal_seconds=180)
    db = open_db(a.out,cfg)
    with db:
        db.execute('create table if not exists firsts (idx integer primary key, item blob)')
    startup = cpu()-start
    stats = Counter()
    print('setup',sha(raw(cfg)),round(startup,4),flush=True)
    for i in range(a.start+a.lane,a.end,a.stride):
        row = book['parts']['train'][i]
        key = row['digest'],'train',i
        if db.execute('select 1 from attempts where parent=?',(key[0],)).fetchone():
            continue
        record = sealed(db,i,lambda:plan(row,lib,players,tables,price,db,i))
        require(record['cpu']+startup<180.,'cold proposal budget')
        observed = db.execute('select item from firsts where idx=?',(i,)).fetchone()[0]
        require(record['pledge']==sha(observed),'unsealed first action')
        use_rtl = a.rtl_every>0 and (i-a.start)%a.rtl_every==0
        item = verify(row,lib,record,use_rtl)
        item.update(index=i,setup=startup,peak=resource.getrusage(0).ru_maxrss)
        with db:
            db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(item),5)))
        stats.update(n=1,mapped=len(item['metrics']),rtl=len(item['rtl']),
                     errors=sum('area' not in m for k in ('metrics','rtl') for m in item[k].values()))
        print(i,dict(stats),*(round(x,3) for x in [record['cpu'],item['proof'],item['map_cpu'],
              item['rtl_cpu'],cpu()-start,time.monotonic()-wall]),item['peak'],flush=True)
        gc.collect()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('book','folder','out'):
        p.add_argument(key,type=Path)
    for k,v in dict(start=3712,end=3800,rtl_every=19,lane=0,stride=1).items():
        p.add_argument('--'+k,type=int,default=v)
    a = p.parse_args()
    require((3458<=a.start<a.end<=3584 or 3712<=a.start<a.end<=3800)
            and 0<=a.lane<a.stride and a.rtl_every>=0,'training window')
    run(a)
