"""Search complete prefix programs and project a trained actor onto blocks.

The signed actor proposes edge probabilities. Restrict and normalize
their product over each block's legal actions. Condition one whole block
at a time, auditing descent and comparing with exhaustive enumeration.
The exhaustive result is an optimum of the learned surrogate only.
"""
from block_moves import (
    Path, Prefix, bundle, canonical, classical, four, groups, lru_cache,
    program, require, sha,
)
from block_math import (
    Terms, atlas, blocks, conditional, design, direct, np, time_metric,
    torch, transfer, code as algebra,
)
from block_price import estimate, load, menu, code as learner
from interval_actor import Price, load_actor, mirror, origin, code as actor_code
from expectation import Menu
from torch.nn import functional as F
from switch_barrier import certificate, code as barrier_code
from itertools import product
from math import sqrt

RATES = (0.,.12,.27,.45,.7,1.,1.5,2.25,3.5,5.5,9.)


def code():
    return sha(Path(__file__).read_bytes()+(algebra()+learner()+actor_code()+barrier_code()).encode())


@lru_cache(None)
def shape(n):
    """Reuse the balanced depth feature, replacing the demand incidence."""
    old = menu(n,0)
    index = {(a+1,b):idx for idx,(a,b) in enumerate(old.resources.tolist())}
    edges,loads,sets = [],[],[]
    for i,j in old.ends.tolist():
        used = bundle(i+1,j)
        sets.append(used)
        for item in sorted(used):
            edges.append((j-1)*n+i)
            loads.append(index[item]*n+j-1)
    require(len(edges)==len(old.route), 'interval size')
    return Menu(n,0,old.x,old.ends,old.resources,old.edges,torch.tensor(edges),
                torch.tensor(loads),old.mask,tuple(sets))


def price(terms):
    h = shape(terms.n)
    a,b = h.resources.T
    loc = (b-1)*h.n+a
    return Price(terms.unit[:,loc],terms.payment,terms.fixed,terms.through,
                 terms.local,terms.tail,terms.initial,terms.beta).freeze()


def probabilities(n, edges):
    """Unit-temperature when a block has one carry decision.

    Use a square-root temperature for a block of m decisions to avoid
    premature concentration from summing m log-probabilities.
    """
    values = []
    for block in blocks(n):
        low = block.start-1
        rows = torch.arange(low,block.stop-1)
        logits = edges[:,rows,block.predecessor+low].clamp_min(1.e-60).log()
        values.append((logits.sum(2)/sqrt(len(rows))).softmax(1))
    return values


def enumerate_all(terms, separate):
    table = transfer(terms,separate)
    ids,_ = atlas(terms.n)
    return time_metric(*table.grid(ids),terms.beta)


def indices(n, positions):
    rank = torch.zeros(len(positions),dtype=torch.long)
    for b,ids in zip(blocks(n),positions.T,strict=True):
        rank = rank*len(b.actions)+ids
    require(torch.equal(atlas(n)[0][rank],positions), 'incorrect atlas address')
    return rank


def rollout(terms, predictions, writer, separate=False):
    n = terms.n
    k = len(terms.fixed)
    fees = n*torch.tensor(RATES,dtype=torch.float64).repeat(k)
    ids = torch.arange(k).repeat_interleave(len(RATES))
    h = shape(n)
    arcs = price(terms).cut(ids)
    if writer=='mirror':
        edges = mirror(h,arcs,fees,steps=5,separate=separate)
    elif writer=='neutral':
        edges = origin(h,arcs,fees).softmax(2)
    else:
        with torch.no_grad():
            edges = writer(h,arcs,fees,separate)[-1]
    h.verify(edges)
    weights = probabilities(n,edges)
    table = transfer(terms.cut(ids),separate)
    profile,track = conditional(table,weights,fees)
    outcome = indices(n,profile)
    picked = predictions[ids,outcome]
    objective = picked[:,0]+fees*picked[:,1]
    require((objective-track[:,-1]).abs().max()<1.e-7,'changed rounded action')
    all_values = predictions[ids,:,0]+fees[:,None]*predictions[ids,:,1]
    gap = objective-all_values.amin(1)
    require(gap.min()>=-1.e-7, 'better than exhaustive')
    offered = np.zeros(predictions.shape[:2],dtype=bool)
    offered[ids.numpy(),outcome.numpy()] = True
    diagnostic = dict(trials=len(ids), lower=int((track[:,0]>track[:,-1]+1.e-7).sum()),
                      increased=int((track.diff(dim=1)>1.e-7).sum()),
                      drop=float((track[:,0]-track[:,-1]).sum()),
                      plans=int(offered.sum()), optimum=int((gap.abs()<1.e-7).sum()),
                      gap=float(gap.sum()), maximum=float(gap.max()))
    return offered,diagnostic


def score(pred,limit=1.84):
    area,delay = pred[...,0], pred[...,1]
    return np.log(area)+2.4*np.maximum(0.,delay-limit)**2+.8*np.maximum(0.,delay-1.98)


def order(pred, legal, encodings):
    """One low-risk choice, one softer deadline, one larger margin.

    All three are submitted before any measurement. Reusing a cell or
    encoding incurs a small diversity penalty for later tickets.
    """
    require(pred.ndim==3 and pred.shape[2]==2 and np.all(np.isfinite(pred)) and
            np.all(pred>0.) and legal.shape==pred.shape[:2], 'bad price grid')
    encodings = np.asarray(encodings)
    remaining = legal.copy()
    fee = np.zeros(len(encodings))
    result = []
    for margin in (1.84,1.96,1.65):
        if not remaining.any():
            break
        values = score(pred,margin)+fee[:,None]
        i,j = np.unravel_index(np.argmin(np.where(remaining,values,np.inf)),values.shape)
        require(remaining[i,j], 'ineligible selection')
        result.append((int(i),int(j)))
        remaining[i,j] = False
        fee[i] += .025
        fee += .01*(encodings==encodings[i])
    require(result, 'no submissions')
    return result


@lru_cache(None)
def template_ids(n):
    _,programs = atlas(n)
    return {tag:programs.index(classical(n,tag)) for tag in ('linear','bk','sk')}


def template_mask(n, k):
    mask = np.zeros((k,len(atlas(n)[0])),dtype=bool)
    mask[:,list(template_ids(n).values())] = True
    return mask


def proposal(body, tree, predicted=None):
    item = dict(cell=int(body),jump=tree.jump,**tree.description())
    if predicted is not None:
        item.update(area=float(predicted[0]),delay=float(predicted[1]))
    return item


def tickets(n, pred, eligible, encodings):
    _,programs = atlas(n)
    items = order(pred,eligible,encodings)
    return [proposal(i,programs[j],pred[i,j]) for i,j in items]


def heuristic(w, cells):
    """Classical shortlist from measured *structural* block deltas.

    Replace each block alone in the actual ripple AIG. Add those size
    and depth deltas to shortlist from the entire product. Rerender the
    shortlist, including all standard templates, before selecting. ABC
    and measured timing are unavailable throughout this procedure.
    """
    n = w-1
    profiles,trees = atlas(n)
    profiles = profiles.numpy()
    scores = np.zeros((len(cells),len(trees),2))
    probes = 0
    admitted = template_mask(n,len(cells))

    def proxy(z):
        out = np.array(z,dtype=np.float64)
        out[...,0] = np.maximum(1.,out[...,0]*.62)
        out[...,1] = np.maximum(.45,.20+out[...,1]*.025)
        return out

    for i,b in enumerate(cells):
        line = classical(n,'linear')
        cache = {}
        def measure(t):
            if t not in cache:
                cache[t] = np.asarray(b.graph(w,t).score(),dtype=np.float64)
            return cache[t]
        root = measure(line)
        values = np.broadcast_to(root,(len(trees),2)).copy()
        for column,block in enumerate(blocks(n)):
            measurements = []
            for jumps in block.actions:
                row = Prefix(line.jump[:block.start-1]+jumps+line.jump[block.stop-1:])
                measurements.append(measure(row)-root)
            values += np.stack(measurements)[profiles[:,column]]
        costs = proxy(values)
        for limit in (1.84,1.96,1.65):
            idx = np.argsort(score(costs,limit),kind='stable')[:8]
            admitted[i,idx] = True
        scores[i] = costs
        for j in np.flatnonzero(admitted[i]):
            scores[i,j] = proxy(measure(trees[j]))
        probes += len(cache)
    return scores,admitted,dict(renders=probes,shortlisted=int(admitted.sum()))


def offsets(n):
    return product(*({1:(0,),2:(0,),4:(0,1),8:(0,1,3),16:(0,1,3,5)}[stop-start]
                     for start,stop in groups(n)))


@lru_cache(None)
def switches(n):
    root = len(classical(n,'sk').inventory())
    rows = []
    for setting in offsets(n):
        path = four(n,setting)
        a,b,c = (len(path[k].inventory()) for k in ('left','right','both'))
        if c>=root or min(a,b)<root:
            continue
        proof = certificate(n,setting)
        require(proof['start']==root and proof['end']==c,'structural bill')
        # For widths of at least sixteen, require that *every* order of
        # these same single-output replacements includes an uphill step.
        if n>=15 and proof['rises']==0:
            continue
        rows.append((setting,path))
    require(rows and canonical(n) in [r[0] for r in rows], 'missing coordinated path')
    return rows


def switch_offer(n, cell, which):
    paths = switches(n)
    setting,p = paths[which]
    arms = [proposal(cell,p[name]) for name in ('both','left','right')]
    cert = certificate(n,setting)
    note = dict(options=len(paths),shift=setting,root=p['root'].description(),
                guarantee={k:v for k,v in cert.items() if k!='blocks'})
    return arms,note


def choose_switch(terms, cell):
    """Select the final program only. The two partials measure causality."""
    paths = switches(terms.n)
    programs = [p['both'] for _,p in paths]
    split,h = design(terms.n,programs)
    choice = terms.cut(torch.full((len(programs),),cell,dtype=torch.long))
    values = time_metric(*direct(choice,split,h),terms.beta).detach().numpy()
    return switch_offer(terms.n,cell,int(score(values).argmin()))


def fixed_switch(n,cell):
    idx = next(i for i,(setting,_) in enumerate(switches(n)) if setting==canonical(n))
    return switch_offer(n,cell,idx)


def structural_switch(n,cell,body):
    rows = [body.graph(n+1,p['both']).score() for _,p in switches(n)]
    values = np.asarray([(a*.62,.20+.025*d) for a,d in rows])
    return switch_offer(n,cell,int(score(values).argmin()))


def test():
    torch.set_num_threads(1)
    from block_price import Surface
    from interval_actor import Actor
    torch.manual_seed(6902)
    actor = Actor().eval()
    net = Surface().eval()
    count = 0
    for n in (11,15,23,31):
        x = (torch.rand(2,9),torch.rand(2,n+1,12),torch.tensor([n*18.,n*19.]),
             torch.rand(2,27,44),torch.full((2,27),n*18./27.))
        with torch.no_grad():
            terms = net(x)
        menu = shape(n)
        for separate in (False,True):
            _,programs = atlas(n)
            values = enumerate_all(terms,separate)
            # Confirm exact graph realization and correct resource
            # numbering against the original per-edge expectation code.
            sample = programs[::max(1,len(programs)//10)]
            split,usage = design(n,sample,separate)
            ids = torch.zeros(len(sample),dtype=torch.long)
            edges = F.one_hot(split,n).double()
            here = torch.stack(price(terms).cut(ids).evaluate(menu,edges,separate),1)
            there = time_metric(*direct(terms.cut(ids),split,usage),terms.beta)
            require((here-there).abs().max()<1.e-7,'changed price on same wiring')
            for method in (actor,'mirror','neutral'):
                mask,z = rollout(terms,values,method,separate)
                chosen = tickets(n,values.numpy(),mask,[0,1])
                require(0<len(chosen)<=3 and z['increased']==0,'selection')
                count += z['trials']
        for chosen,note in (choose_switch(terms,0),fixed_switch(n,0)):
            require(len(chosen)==3 and note['options']>0,'missing treatment')
        print(n+1,len(programs),len(switches(n)),count,flush=True)


if __name__ == '__main__':
    test()
