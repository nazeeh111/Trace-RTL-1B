"""Learn joint prices for a choice of cell and a multi-output prefix.

Only the cell's *ripple* graph and its carry taps enter the network. The
architecture sees neither the measured alternative graphs nor a parent
identifier or mutant name. Each area estimate pays a learned cell cost,
a per-predecessor adjustment and a single charge per demanded interval.
The same representation predicts carry, local and output delays.
"""
from block_math import Path, Terms, code as algebra, np, require, sha, torch
from collect_spans import Graph
from span_model import (
    F, Quantized, features, links, menu, net, nn, quantized, read, replace, store,
    code as representation,
)
from pathgrad import DIM, fields, code as cuts


def code():
    return sha(Path(__file__).read_bytes()+(algebra()+representation()+cuts()).encode())


def neighborhood(cell):
    """Aggregate cut features by load, inversion count and pin skew."""
    inputs = cell['inputs']
    gates = cell['gates']
    outputs = cell['out']
    g = Graph(inputs)
    for a,b in gates:
        require(0<=a<2*len(g.gates) and 0<=b<2*len(g.gates), 'invalid dependency')
        g.add(a,b)
    g.out = outputs
    require(sha(g.binary())==cell['trace']['anchor'], 'changed input graph')
    desc = np.zeros((len(g.gates),4),np.int32)
    desc[inputs+1:,:2] = gates
    pins = np.asarray(outputs,np.int32)
    np.add.at(desc,(pins>>1,2+(pins&1)),1)
    x = fields(desc,inputs)[0][inputs+1:]
    fan = np.where(x[:,4]>0,0,np.where(x[:,5]>0,2,1))
    inv = np.rint(2*x[:,13]).astype(np.int64)
    skew = np.where(x[:,19]>0,0,np.where(x[:,12]<=.25,1,2))
    ids = fan*9+inv*3+skew
    totals = np.zeros((27,DIM),np.float32)
    np.add.at(totals,ids,x)
    count = np.bincount(ids,minlength=27).astype(np.float32)
    require(count.sum()==len(gates)==cell['trace']['score'][0], 'incomplete cut counts')
    return totals/np.maximum(1.,count[:,None]),count


def observe(cell):
    a,b,c = features(cell['trace'])
    return (np.asarray(a,np.float32),np.asarray(b,np.float32),np.float32(c),
            *neighborhood(cell))


def combine(rows):
    return tuple(torch.from_numpy(np.stack(column)) for column in zip(*rows,strict=True))


class Surface(nn.Module):
    def __init__(self,width=32,mode='full'):
        super().__init__()
        require(12<=width<=96 and mode in ('full','trace'), 'block architecture')
        self.cfg = dict(width=width,mode=mode)
        self.local = net(DIM,width,width)
        self.gate = nn.Linear(width,1)
        self.pin = net(12,width,width)
        self.context = nn.Sequential(nn.Linear(9+4*width,width),nn.LayerNorm(width),
                    nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.global_ = nn.Linear(width,2)
        self.site = net(2*width,width,width)
        self.finish = nn.Linear(width,1)
        self.arc = nn.Sequential(nn.Linear(2*width+16,width),nn.SiLU(),
                    nn.Linear(width,width),nn.SiLU(),nn.Linear(width,5))

    def forward(self, data):
        context, pins, size, neighbors, count = data
        h = menu(pins.size(1)-1,0)
        if self.cfg['mode']=='trace':
            neighbors = torch.zeros_like(neighbors)
            count = torch.zeros_like(count)
            count[:,0] = size
        gates = self.local(neighbors)
        amounts = count/size[:,None]
        pool = lambda v: (v*amounts[:,:,None]).sum(1)
        lanes = self.pin(pins)
        global_state = self.context(torch.cat([
            context,lanes.mean(1),lanes.amax(1),pool(gates),pool(gates.square())],1))
        broadcast = global_state[:,None].expand(-1,h.n+1,-1)
        z = self.site(torch.cat([lanes,broadcast],2))
        finish = .008 + .44*self.finish(z).squeeze(2).sigmoid()
        correction,start = self.global_(global_state).unbind(1)
        baseline = .28 + .70*self.gate(gates).squeeze(2).sigmoid()
        fixed = (baseline*count).sum(1)*(1.+.15*correction.tanh())
        # Only endpoint geometry is reused from the balanced menu.
        # The local left-complete tree has the same ceil(log2 length)
        # depth. The actual interval sets come from block_moves.bundle.
        edge = torch.cat([links(z,h.ends),h.x[None].expand(len(size),-1,-1)],2)
        unit,delta,step,entry,depth = self.arc(edge).unbind(2)
        extra = h.stagger(.005+3.95*unit.sigmoid()).flatten(1)
        adjustment = h.stagger(1.85*delta.tanh()*h.x[:,0])
        through = h.stagger(.004+.103*step.sigmoid())
        ready = h.stagger(.04+1.45*entry.sigmoid()+.14*depth.sigmoid()*h.x[:,7]*6)
        return Terms(fixed,extra,adjustment,through,ready,finish,.035+.92*start.sigmoid())


def estimate(data):
    """A unit-cost, gate-count control using the same legal programs."""
    _,pins,size,_,_ = data
    n = pins.size(1)-1
    h = menu(n,0)
    mask = h.mask.float()[None].expand(len(size),-1,-1)
    start = h.stagger((.46+.096*h.x[:,7]*6)[None].expand(len(size),-1))
    return Terms(size*.62,torch.full((len(size),n*n),1.65),mask*0.,mask*.055,start,
                 torch.full((len(size),n+1),.13),torch.full((len(size),),.30))


def save(path,model,report,compressed=False):
    state = model.state_dict()
    if compressed:
        for k,m in model.named_modules():
            if isinstance(m,nn.Linear):
                q,s = quantized(state.pop(k+'.weight'))
                state[k+'.q'],state[k+'.scale'] = q,s
    return store(path,state,dict(kind='grouped-carry-prices',engine=code(),cfg=model.cfg,
              training=report,precision='int8' if compressed else 'float32'))


def load(path):
    info,weights = read(path)
    require(info['kind']=='grouped-carry-prices' and info['engine']==code(),'changed model')
    model = Surface(**info['cfg'])
    layers = {}
    if info['precision']=='int8':
        for k,op in model.named_modules():
            if not isinstance(op,nn.Linear):
                continue
            q = weights.pop(k+'.q')
            s = weights.pop(k+'.scale')
            require(q.dtype==torch.int8 and torch.isfinite(s).all() and (s>0).all(),
                    'invalid signed weight')
            weights[k+'.weight'] = q.float()*s[:,None]
            layers[k] = Quantized(q,s,weights[k+'.bias'])
    else:
        require(info['precision']=='float32','precision')
    require(all(torch.isfinite(v).all() for v in weights.values()),'nonfinite model')
    model.load_state_dict(weights,strict=True)
    for k,op in layers.items():
        replace(model,k,op)
    return model.eval(),info
