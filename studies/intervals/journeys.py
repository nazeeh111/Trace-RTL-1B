"""Two-step, branching changes to consumers of a shared carry tree.

A first edit converts some consumers of one Sklansky block. After
committing, the agent can retain that graph, complete the block or use
the release of its old intervals to change another block as well.
The terminal groups differ in which remaining outputs they modify.
No mapped cost enters the definition of a move or a state observation.
"""
from block_moves import (
    Path, Prefix, classical, dataclass, groups, lru_cache, partition, program,
    require, sha,
)
from block_price import (
    DIM, features, neighborhood, np, torch, code as signals,
)
from collect_blocks import (
    identity, raw, random, restore, trace, code as donor,
)
from collect_spans import cell
from switch_barrier import certificate, code as proof
from itertools import product


def code():
    return sha(Path(__file__).read_bytes()+(signals()+donor()+proof()).encode())


@dataclass(frozen=True)
class Completion:
    offsets: tuple
    final: Prefix
    other: Prefix


@dataclass(frozen=True)
class Choice:
    first: Prefix
    continuations: tuple


def bills(t):
    return len(t.inventory())


def candidates(n):
    """Examine two first groups, or three for the largest width.

    A 12-bit datapath has two full four-output suffix groups, a 16-bit
    one has two orientations of one eight-output group and a 24-bit
    one has two eight-output groups. A 32-bit circuit instead admits
    three different starting points in the largest block.
    """
    g = groups(n)
    m = max(b-a for a,b in g)
    for i,(start,stop) in enumerate(g):
        if stop-start!=m:
            continue
        for shift in ((1,3,5) if m==16 else (1,)):
            x,y = partition(m,shift)
            if bills(Prefix(x))>bills(Prefix(y)):
                x,y = y,x
            yield i,shift,x,y
            if n==15:
                yield i,shift,y,x


def branch(n,i,shift,x,y):
    """Two distinct completions where the inventory permits.

    Enumerate possible secondary shifts and take the two extremes of
    final resource use. Require both partial changes to have at least
    the initial interval count. Break ties by logic depth then shifts.
    """
    g = groups(n)
    start,stop = g[i]
    root = classical(n,'sk')
    before = bills(root)
    first = Prefix(root.jump[:start-1]+x+root.jump[stop-1:])
    allowed = []
    for j,(a,b) in enumerate(g):
        if j==i:
            allowed.append((shift,))
        else:
            allowed.append({1:(0,),2:(0,),4:(0,1,2,3),8:(0,1,3,7)}[b-a])
    choices = []
    for offsets in product(*allowed):
        final = program(n,offsets)
        other = Prefix(final.jump[:start-1]+y+final.jump[stop-1:])
        if min(bills(first),bills(other))<before or bills(final)>=before:
            continue
        choices.append(Completion(offsets,final,other))
    require(choices,'missing continuation')
    rank = lambda c: (bills(c.final),c.final.description()['depth'],c.offsets)
    most,least = min(choices,key=rank),max(choices,key=rank)
    options = (least,) if most==least else (least,most)
    for c in options:
        proof = certificate(n,c.offsets)
        require(n==11 or proof['rises']>0, 'uncertified trajectory')
        require(len({root,first,c.other,c.final})==4,'missing vertex')
        for z,a,b,t in zip(root.jump,first.jump,c.other.jump,c.final.jump,strict=True):
            require(sorted((z,t))==sorted((a,b)), 'noncomplementary changes')
    return Choice(first,options)


@lru_cache(None)
def paths(n):
    result = tuple(branch(n,*item) for item in candidates(n))
    require(len({c.first for c in result})==len(result)>1,'duplicate first action')
    require({len(c.continuations) for c in result}=={1 if n==11 else 2},
            'unequal continuation counts')
    return result


def material(row,lib):
    values = restore(row)
    w = row['width']
    bodies = [cell(values,w,lib,'free',k)[0] for k in range(3)]
    require([b.encoding for b in bodies]==list(range(3)),'encoding order')
    default = random.Random('carry.cell.1/'+row['digest']).randrange(3)
    return values,bodies,default


# 9 context and 24 pin statistics from a cell's ripple graph. 27 normalized
# cut counts and DIM means come from the current pre-mapping graph. The
# remaining 18 coordinates describe only the current interval prescription.
STATE = 9+24+27+DIM+18
INPUT = 3*STATE+1


def observation(base,tree,g,h):
    context,pins,total = base
    pins = np.asarray(pins,np.float32)
    count,depth = g.score()
    shape = tree.description()
    cuts,mass = neighborhood(dict(inputs=g.n,gates=g.gates[g.n+1:],out=g.out,
                         trace=dict(score=(count,depth),anchor=h)))
    means = (cuts*mass[:,None]).sum(0)/count
    n = tree.n
    x = np.asarray(tree.jump)
    sk = np.asarray(classical(n,'sk').jump)
    pos = np.arange(1,n+1)/n
    active = (x!=sk)
    extra = [
        count/(24*(n+1)),count/total-1,depth/80.,depth/(3*n),
        shape['resources']/n,shape['reuse']/(4*n),shape['depth']/n,
        x.mean()/n,x.max()/n,x.std()/n,np.mean(x==1),np.mean(x>=4),
        np.mean(x[1:]!=x[:-1]),active.mean(),(pos*active).mean(),
        (pos*pos*active).mean(),(sk-x).sum()/(n*n),np.mean(x>sk),
    ]
    vector = np.concatenate((context,pins.mean(0),pins.std(0),mass/count,means,extra))
    require(vector.shape==(STATE,) and np.isfinite(vector).all(), 'invalid observation')
    return np.round(vector,7).tolist()


def describe(w,bodies,default,initial=False):
    """Render the observed states only. No mapper or timing API is used."""
    root = classical(w-1,'sk')
    options = paths(w-1)
    pool = {}
    catalog = {}
    roots = []
    branches = []
    final = []
    for b in bodies:
        ctx = features(trace(b,w))
        def visit(tree):
            g = b.graph(w,tree)
            h = sha(g.binary())
            if h not in pool:
                pool[h] = g
                catalog[h] = dict(encoding=b.encoding,jump=tree.jump,score=g.score(),
                                  x=observation(ctx,tree,g,h))
            require(catalog[h]['encoding']==b.encoding and catalog[h]['jump']==tree.jump,
                    'multiple labels for one graph')
            return h
        roots.append(visit(root))
        for i,node in enumerate(options):
            first = visit(node.first)
            ends = [] if initial else [visit(c.final) for c in node.continuations]
            for h in ends:
                if h not in final:
                    final.append(h)
            branches.append(dict(encoding=b.encoding,branch=i,first=first,ends=ends))
    require(len({a['first'] for a in branches})==len(branches), 'duplicate first graph')
    view = dict(width=w,default=default,bodies=list(map(identity,bodies)),
                roots=roots,branches=branches,final=final,catalog=catalog)
    return view,pool


def features_for(view):
    """Return the first-, second- and one-step information sets.

    The first network sees only a root and the immediate proposed graph.
    The direct one-step control instead sees the proposed final graph.
    Both use a shared frame of reference from the designated Sklansky
    graph. Coordinate zero in each choice set always means hold.
    """
    roots = view['roots']
    nominal = roots[view['default']]
    catalog = view['catalog']
    states = {h:np.asarray(item['x'],np.float32) for h,item in catalog.items()}
    def edge(a,b):
        x,y,z = states[a],states[b],states[nominal]
        return np.concatenate([x,4*(y-x),4*(y-z),np.asarray([a==b],np.float32)])
    hold = edge(nominal,nominal)
    starts = [hold]
    continuations = []
    direct = [hold]
    for a in view['branches']:
        before = roots[a['encoding']]
        h = a['first']
        starts.append(edge(before,h))
        continuations.append([edge(h,g) for g in [h,*a['ends']]])
    for h in view['final']:
        direct.append(edge(roots[catalog[h]['encoding']],h))
    arrays = tuple(torch.from_numpy(np.stack(v)) for v in (starts,continuations,direct))
    require(all(x.shape[-1]==INPUT and torch.isfinite(x).all() for x in arrays), 'state features')
    return arrays


def check():
    for n in (11,15,23,31):
        root = classical(n,'sk')
        print(n+1,'before',bills(root),'first edits',len(paths(n)))
        for idx,move in enumerate(paths(n)):
            for c in move.continuations:
                bound = certificate(n,c.offsets)
                print(idx, list(c.offsets),bills(move.first),bills(c.other),bills(c.final),
                      bound['rises'],bound['sum_up'],flush=True)


if __name__ == '__main__':
    check()
